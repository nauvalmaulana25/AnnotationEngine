"""
AnnotationEngine Desktop - DINOv2 Keypoint Service
"""
import logging
import math
import os
from collections import defaultdict

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, AutoModel
from typing import List, Dict, Any, Optional, Callable, Tuple
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)

from annotation_engine.services.device import DEVICE_AUTO, torch_device
from annotation_engine.services.keypoint_references import (
    detect_keypoint_pairs,
    object_axes,
    polygon_centroid,
)

# DINOv2 divides the image into 14x14 patches. 518 is 14 * 37, so a square
# 518px crop gives a clean 37x37 feature grid for sub-pixel interpolation.
DINOV2_IMAGE_SIZE = 518
DINOV2_PATCH_SIZE = 14
DINOV2_MEAN = (0.485, 0.456, 0.406)
DINOV2_STD = (0.229, 0.224, 0.225)


class DINOv2KeypointService:
    """DINOv2-based zero-shot keypoint transfer."""

    # Mirrored-pair matching.  Two eyes produce two peaks of nearly the same
    # similarity map, and one argmax per label cannot tell them apart.
    PAIR_SUPPRESS_FACTOR = 0.45   # NMS radius, as a share of eye separation
    PAIR_COLLAPSE_FACTOR = 0.55   # below this share the peaks are one eye
    PAIR_DEFAULT_SEPARATION = 0.15  # share of the 518px crop when unknown
    
    def __init__(self, model_name: str = "facebook/dinov2-small",
                 device: str = DEVICE_AUTO):
        """
        Initialize DINOv2 keypoint service.
        
        Args:
            model_name: Hugging Face model name (dinov2-small, dinov2-base, dinov2-large, dinov2-giant)
            device: Inference device preference (``auto``, ``cpu``, ``cuda:0``…)
        """
        self.model_name = model_name
        self.device_preference = device
        self.device = torch_device(device)
        
        logger.info("Loading DINOv2 model: %s on %s", model_name, self.device)
        
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        
        # Patch size for DINOv2
        self.patch_size = 14
        
        logger.info("DINOv2 loaded successfully")
    
    @torch.no_grad()
    def extract_features(self, image: Image.Image) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Extract DINOv2 features from image.
        
        Returns:
            (features, (height, width)) where features shape is [1, num_patches+1, hidden_dim]
        """
        # Prepare image
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        
        # Get model outputs
        outputs = self.model(**inputs)
        
        # last_hidden_state: [1, num_patches+1, hidden_dim]
        # First token is CLS, rest are patch tokens
        features = outputs.last_hidden_state
        
        # Get original image size
        width, height = image.size
        
        return features, (height, width)
    
    def _get_patch_grid(self, height: int, width: int) -> Tuple[int, int]:
        """Calculate patch grid size."""
        h_patches = height // self.patch_size
        w_patches = width // self.patch_size
        return h_patches, w_patches
    
    def _keypoint_to_patch(self, keypoint: Dict, h_patches: int, w_patches: int, 
                          height: int, width: int) -> Tuple[int, int]:
        """Convert keypoint coordinates to patch indices."""
        x, y = keypoint['x'], keypoint['y']
        
        # Normalize to [0, 1]
        norm_x = x / width
        norm_y = y / height
        
        # Convert to patch indices
        patch_x = int(norm_x * w_patches)
        patch_y = int(norm_y * h_patches)
        
        # Clamp
        patch_x = max(0, min(patch_x, w_patches - 1))
        patch_y = max(0, min(patch_y, h_patches - 1))
        
        return patch_y, patch_x  # (row, col)
    
    def _patch_to_keypoint(self, patch_y: int, patch_x: int, 
                          h_patches: int, w_patches: int,
                          height: int, width: int) -> Tuple[float, float]:
        """Convert patch indices back to keypoint coordinates."""
        # Center of patch
        norm_x = (patch_x + 0.5) / w_patches
        norm_y = (patch_y + 0.5) / h_patches
        
        x = norm_x * width
        y = norm_y * height
        
        return x, y
    
    @torch.no_grad()
    def match_keypoints(
        self,
        target_features: torch.Tensor,
        target_size: Tuple[int, int],
        reference_features: torch.Tensor,
        reference_size: Tuple[int, int],
        reference_keypoints: List[Dict],
        similarity_threshold: float = 0.4
    ) -> List[Dict]:
        """
        Match keypoints from reference to target using cosine similarity.
        
        Args:
            target_features: Target image features [1, N+1, D]
            target_size: (height, width) of target image
            reference_features: Reference image features [1, M+1, D]
            reference_size: (height, width) of reference image
            reference_keypoints: List of keypoints in reference image
            similarity_threshold: Minimum cosine similarity
            
        Returns:
            List of matched keypoints in target image coordinates
        """
        # Remove CLS token (first token)
        target_patches = target_features[0, 1:, :]  # [N, D]
        reference_patches = reference_features[0, 1:, :]  # [M, D]
        
        # Normalize for cosine similarity
        target_norm = F.normalize(target_patches, p=2, dim=1)
        reference_norm = F.normalize(reference_patches, p=2, dim=1)
        
        # Compute similarity matrix: [M, N]
        similarity = torch.mm(reference_norm, target_norm.t())
        
        # Get patch grid sizes
        target_h, target_w = target_size
        ref_h, ref_w = reference_size
        target_h_patches, target_w_patches = self._get_patch_grid(target_h, target_w)
        ref_h_patches, ref_w_patches = self._get_patch_grid(ref_h, ref_w)
        
        matched_keypoints = []
        
        for kp in reference_keypoints:
            # Convert keypoint to reference patch index
            ref_patch_y, ref_patch_x = self._keypoint_to_patch(
                kp, ref_h_patches, ref_w_patches, ref_h, ref_w
            )
            ref_patch_idx = ref_patch_y * ref_w_patches + ref_patch_x
            
            # Get similarity scores for this reference patch
            scores = similarity[ref_patch_idx]  # [N]
            
            # Find best match above threshold
            max_score, best_idx = scores.max(dim=0)
            
            if max_score.item() >= similarity_threshold:
                # Convert target patch index to coordinates
                target_patch_y = best_idx.item() // target_w_patches
                target_patch_x = best_idx.item() % target_w_patches
                
                x, y = self._patch_to_keypoint(
                    target_patch_y, target_patch_x,
                    target_h_patches, target_w_patches,
                    target_size[0], target_size[1]
                )
                
                matched_keypoints.append({
                    'x': x,
                    'y': y,
                    'label': kp.get('label', 'keypoint'),
                    'score': max_score.item(),
                    'reference_label': kp.get('label', 'keypoint')
                })
        
        return matched_keypoints
    
    def transfer_keypoints(
        self,
        target_image_path: str,
        reference_data: List[Dict],
        similarity_threshold: float = 0.4,
        consensus_votes: int = 2,
        nms_distance: float = 0.05,
        progress_callback: Optional[Callable[[int, str], None]] = None
    ) -> List[Dict]:
        """
        Transfer keypoints from multiple reference images to target.
        
        Args:
            target_image_path: Path to target image
            reference_data: List of dicts with 'image_path' and 'keypoints'
            similarity_threshold: Minimum cosine similarity for matches
            consensus_votes: Minimum number of references agreeing on a keypoint
            nms_distance: NMS distance as fraction of image diagonal
            progress_callback: Optional progress callback
            
        Returns:
            List of consensus keypoints
        """
        if progress_callback:
            progress_callback(10, "Loading target image...")
        
        # Load target image
        target_image = Image.open(target_image_path).convert('RGB')
        target_features, target_size = self.extract_features(target_image)
        
        if progress_callback:
            progress_callback(30, "Loading reference images...")
        
        # Process each reference
        all_matches = []
        total_refs = len(reference_data)
        
        for i, ref in enumerate(reference_data):
            if progress_callback:
                progress_callback(
                    30 + int((i / total_refs) * 50),
                    f"Processing reference {i+1}/{total_refs}"
                )
            
            ref_image = Image.open(ref['image_path']).convert('RGB')
            ref_features, ref_size = self.extract_features(ref_image)
            
            matches = self.match_keypoints(
                target_features, target_size,
                ref_features, ref_size,
                ref['keypoints'],
                similarity_threshold
            )
            
            # Add reference index to matches
            for match in matches:
                match['reference_idx'] = i
            
            all_matches.extend(matches)
        
        if progress_callback:
            progress_callback(80, "Applying consensus filtering...")
        
        # Consensus filtering: group by label and position
        consensus_keypoints = self._consensus_filter(
            all_matches, target_image.size, consensus_votes, nms_distance
        )
        
        if progress_callback:
            progress_callback(100, f"Found {len(consensus_keypoints)} consensus keypoints")
        
        return consensus_keypoints
    
    def _consensus_filter(
        self,
        matches: List[Dict],
        image_size: Tuple[int, int],
        min_votes: int,
        nms_distance: float
    ) -> List[Dict]:
        """Apply consensus filtering and NMS to matches."""
        if not matches:
            return []
        
        width, height = image_size
        diagonal = (width**2 + height**2)**0.5
        nms_threshold = nms_distance * diagonal
        
        # Group by label
        from collections import defaultdict
        label_groups = defaultdict(list)
        for match in matches:
            label_groups[match['label']].append(match)
        
        consensus_keypoints = []
        
        for label, group in label_groups.items():
            if len(group) < min_votes:
                continue
            
            # Cluster by position (simple clustering)
            clusters = []
            for match in group:
                x, y = match['x'], match['y']
                assigned = False
                
                for cluster in clusters:
                    cx, cy = cluster['center']
                    if (x - cx)**2 + (y - cy)**2 < nms_threshold**2:
                        cluster['points'].append((x, y))
                        cluster['scores'].append(match['score'])
                        cluster['refs'].append(match['reference_idx'])
                        assigned = True
                        break
                
                if not assigned:
                    clusters.append({
                        'center': (x, y),
                        'points': [(x, y)],
                        'scores': [match['score']],
                        'refs': [match['reference_idx']]
                    })
            
            # Keep clusters with enough votes
            for cluster in clusters:
                if len(cluster['points']) >= min_votes:
                    # Average position
                    avg_x = sum(p[0] for p in cluster['points']) / len(cluster['points'])
                    avg_y = sum(p[1] for p in cluster['points']) / len(cluster['points'])
                    avg_score = sum(cluster['scores']) / len(cluster['scores'])
                    
                    consensus_keypoints.append({
                        'x': avg_x,
                        'y': avg_y,
                        'label': label,
                        'score': avg_score,
                        'votes': len(cluster['points']),
                        'references': list(set(cluster['refs']))
                    })
        
        return consensus_keypoints
    
    # ------------------------------------------------------------------
    # Object-aware transfer (YOLO-E mask -> DINOv2 keypoints)
    # ------------------------------------------------------------------
    def object_centroid(self, polygon: List) -> Optional[Tuple[float, float]]:
        """Return the area centroid of an object polygon."""
        return polygon_centroid(polygon)

    def _crop_object(
        self, image: Image.Image, polygon: List, margin: int
    ) -> Tuple[Image.Image, Tuple[int, int], List[List[float]]]:
        """Crop to an object's polygon plus a small margin.

        Returns ``(crop, (origin_x, origin_y), polygon_in_crop)``.
        """
        width, height = image.size
        if polygon:
            xs = [float(p[0]) for p in polygon]
            ys = [float(p[1]) for p in polygon]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        else:
            x1, y1, x2, y2 = 0.0, 0.0, float(width), float(height)

        x1 = max(0, int(math.floor(x1 - margin)))
        y1 = max(0, int(math.floor(y1 - margin)))
        x2 = min(width, int(math.ceil(x2 + margin)))
        y2 = min(height, int(math.ceil(y2 + margin)))
        if x2 <= x1:
            x2 = min(width, x1 + 1)
        if y2 <= y1:
            y2 = min(height, y1 + 1)

        crop = image.crop((x1, y1, x2, y2))
        local = [[float(p[0]) - x1, float(p[1]) - y1] for p in polygon]
        return crop, (x1, y1), local

    def _prepare_tensor(
        self, crop: Image.Image, polygon: List
    ) -> Tuple[torch.Tensor, np.ndarray]:
        """Resize a crop, black out the background, and normalize it."""
        size = DINOV2_IMAGE_SIZE
        original_width, original_height = crop.size
        crop = crop.resize((size, size), Image.BILINEAR)

        mask = Image.new("L", (size, size), 0)
        if polygon:
            scale_x = size / max(original_width, 1)
            scale_y = size / max(original_height, 1)
            draw = ImageDraw.Draw(mask)
            draw.polygon(
                [
                    (float(p[0]) * scale_x, float(p[1]) * scale_y)
                    for p in polygon
                ],
                fill=255,
            )
        else:
            mask = Image.new("L", (size, size), 255)

        array = np.asarray(crop, dtype=np.float32) / 255.0
        mask_array = np.asarray(mask, dtype=np.uint8) > 0
        array[~mask_array] = 0.0

        mean = np.asarray(
            getattr(self.processor, "image_mean", None) or DINOV2_MEAN,
            dtype=np.float32,
        )
        std = np.asarray(
            getattr(self.processor, "image_std", None) or DINOV2_STD,
            dtype=np.float32,
        )
        array = (array - mean) / std
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        return tensor, mask_array

    def _patch_tokens(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Run DINOv2 on one prepared crop and return patch tokens + grid side."""
        with torch.no_grad():
            outputs = self.model(pixel_values=tensor.to(self.device))
        patches = outputs.last_hidden_state[0, 1:, :]
        side = int(round(math.sqrt(patches.shape[0])))
        if side * side != patches.shape[0]:
            # Non-square inputs are not expected, but trim to a square grid
            # rather than silently indexing out of range.
            side = max(1, int(math.floor(math.sqrt(patches.shape[0]))))
            patches = patches[: side * side]
        return patches, side

    def _mask_at_grid(
        self, mask: np.ndarray, side: int,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Downsample a square boolean mask to the patch grid."""
        tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
        if device is not None:
            tensor = tensor.to(device)
        small = F.interpolate(tensor, size=(side, side), mode="nearest")
        return small[0, 0] > 0.5

    @staticmethod
    def _subpixel_at(
        heatmap: torch.Tensor, x: int, y: int
    ) -> Tuple[float, float, float]:
        """Return ``(x, y, score)`` refined around an integer peak."""
        height, width = heatmap.shape
        score = float(heatmap[y, x].item())

        def refine(left: float, centre: float, right: float) -> float:
            denominator = left - 2.0 * centre + right
            if abs(denominator) < 1e-6:
                return 0.0
            return max(-1.0, min(1.0, 0.5 * (left - right) / denominator))

        dx = 0.0
        dy = 0.0
        if 0 < x < width - 1:
            dx = refine(
                float(heatmap[y, x - 1]),
                score,
                float(heatmap[y, x + 1]),
            )
        if 0 < y < height - 1:
            dy = refine(
                float(heatmap[y - 1, x]),
                score,
                float(heatmap[y + 1, x]),
            )
        return x + dx, y + dy, score

    @staticmethod
    def _subpixel_peak(heatmap: torch.Tensor) -> Tuple[float, float, float]:
        """Return ``(x, y, score)`` for the strongest point of ``heatmap``."""
        height, width = heatmap.shape
        flat = int(torch.argmax(heatmap).item())
        y, x = divmod(flat, width)
        return DINOv2KeypointService._subpixel_at(heatmap, x, y)

    @staticmethod
    def _top_peaks(
        heatmap: torch.Tensor, count: int, radius: float
    ) -> List[Tuple[float, float, float]]:
        """Strongest ``count`` peaks of ``heatmap``, at least ``radius`` apart.

        Suppression happens on a working copy, while sub-pixel refinement reads
        the untouched map, so a suppressed neighbour can never bias the
        refinement of the next peak.
        """
        work = heatmap.clone()
        height, width = work.shape
        yy, xx = torch.meshgrid(
            torch.arange(height, device=work.device, dtype=work.dtype),
            torch.arange(width, device=work.device, dtype=work.dtype),
            indexing="ij",
        )
        peaks: List[Tuple[float, float, float]] = []
        for _ in range(count):
            flat = int(torch.argmax(work).item())
            y, x = divmod(flat, width)
            if float(work[y, x].item()) <= -1e3:
                break
            peaks.append(
                DINOv2KeypointService._subpixel_at(heatmap, x, y)
            )
            if radius > 0:
                work = work.masked_fill(
                    (xx - x) ** 2 + (yy - y) ** 2 <= radius * radius, -1e4
                )
        return peaks

    @torch.no_grad()
    def match_in_object(
        self,
        target_image_path: str,
        target_polygon: List,
        references: List[Dict],
        similarity_threshold: float = 0.5,
        margin: int = 4,
        progress_callback: Optional[Callable[[int, str], None]] = None,
        pairs: Optional[List[Tuple[str, str]]] = None,
    ) -> List[Dict]:
        """Transfer reference keypoints into one target object.

        Both target and references are cropped to their object polygon, the
        background is blacked out, and DINOv2 patch features are matched with
        cosine similarity.  Multiple references contribute to an averaged
        similarity map per keypoint label.

        Labels that name a mirrored pair (``left_eye``/``right_eye``) are
        matched as one class: DINOv2 has no left/right awareness, so one argmax
        per label picks a side at random.  Instead the two strongest peaks are
        kept and labelled by the half of the object they fall in.  Pass
        ``pairs=[]`` to disable that and get the one-argmax-per-label behaviour.
        """
        if not references:
            return []

        target_image = Image.open(target_image_path).convert("RGB")
        target_crop, target_origin, target_local = self._crop_object(
            target_image, target_polygon, margin
        )
        target_tensor, target_mask = self._prepare_tensor(
            target_crop, target_local
        )
        target_patches, target_grid = self._patch_tokens(target_tensor)
        target_norm = F.normalize(target_patches, dim=1)
        # Masks must live on the model's device: comparing a CPU mask against a
        # CUDA similarity map raises on GPU, which silently lost every DINOv2
        # keypoint in earlier runs.
        target_mask_grid = self._mask_at_grid(
            target_mask, target_grid, device=target_norm.device
        )
        crop_width, crop_height = target_crop.size

        reference_labels: List[str] = []
        for reference in references:
            for keypoint in reference.get("keypoints") or []:
                label = keypoint.get("label") or "keypoint"
                if label not in reference_labels:
                    reference_labels.append(label)
        if pairs is None:
            pairs = detect_keypoint_pairs(reference_labels)
        pair_for_label: Dict[str, Tuple[str, str]] = {}
        for left_label, right_label in pairs:
            pair_for_label[left_label] = (left_label, right_label)
            pair_for_label[right_label] = (left_label, right_label)

        maps_by_label: Dict[str, List[torch.Tensor]] = defaultdict(list)
        votes_by_label: Dict[str, int] = defaultdict(int)
        maps_by_reference: List[Dict[str, torch.Tensor]] = []
        # Per pair: how often each label sat on the positive side of a
        # reference's own axis, and how far apart the two points were.
        left_positive: Dict[Tuple[str, str], int] = defaultdict(int)
        right_positive: Dict[Tuple[str, str], int] = defaultdict(int)
        separations: Dict[Tuple[str, str], List[float]] = defaultdict(list)

        for ref_index, reference in enumerate(references):
            if progress_callback is not None:
                progress_callback(
                    int((ref_index / max(len(references), 1)) * 80),
                    f"Matching reference {ref_index + 1}/{len(references)}",
                )
            reference_polygon = reference.get("polygon") or []
            reference_image = Image.open(
                reference["image_path"]
            ).convert("RGB")
            ref_crop, ref_origin, ref_local = self._crop_object(
                reference_image, reference_polygon, margin
            )
            ref_tensor, _ref_mask = self._prepare_tensor(ref_crop, ref_local)
            ref_patches, ref_grid = self._patch_tokens(ref_tensor)

            ref_width, ref_height = ref_crop.size
            current: Dict[str, torch.Tensor] = {}
            local_points: Dict[str, Tuple[float, float]] = {}
            for keypoint in reference.get("keypoints") or []:
                label = keypoint.get("label") or "keypoint"
                local_x = float(keypoint["x"]) - ref_origin[0]
                local_y = float(keypoint["y"]) - ref_origin[1]
                if not (0 <= local_x < ref_width and 0 <= local_y < ref_height):
                    continue
                patch_x = int(
                    min(ref_grid - 1, max(0, local_x / ref_width * ref_grid))
                )
                patch_y = int(
                    min(ref_grid - 1, max(0, local_y / ref_height * ref_grid))
                )
                reference_feature = ref_patches[
                    patch_y * ref_grid + patch_x
                ]
                similarity = torch.mv(
                    target_norm, F.normalize(reference_feature, dim=0)
                )
                similarity_map = similarity.view(
                    target_grid, target_grid
                ).masked_fill(~target_mask_grid, -1e4)
                upsampled = F.interpolate(
                    similarity_map[None, None],
                    size=(DINOV2_IMAGE_SIZE, DINOV2_IMAGE_SIZE),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                mask_tensor = torch.from_numpy(target_mask).to(upsampled.device)
                upsampled = upsampled.masked_fill(~mask_tensor, -1e4)
                maps_by_label[label].append(upsampled.cpu())
                votes_by_label[label] += 1
                current[label] = upsampled.cpu()
                local_points.setdefault(label, (local_x, local_y))
            maps_by_reference.append(current)

            if pair_for_label and reference_polygon:
                _major, side = object_axes(ref_local)
                for left_label, right_label in pairs:
                    left_point = local_points.get(left_label)
                    right_point = local_points.get(right_label)
                    if left_point is None or right_point is None:
                        continue
                    key = (left_label, right_label)
                    # The side axis is translation-invariant, so raw crop
                    # coordinates can be projected directly.
                    left_side = (
                        left_point[0] * side[0] + left_point[1] * side[1]
                    )
                    right_side = (
                        right_point[0] * side[0] + right_point[1] * side[1]
                    )
                    if left_side > right_side:
                        left_positive[key] += 1
                    else:
                        right_positive[key] += 1
                    separations[key].append(
                        math.hypot(
                            (left_point[0] - right_point[0])
                            / max(ref_width, 1) * DINOV2_IMAGE_SIZE,
                            (left_point[1] - right_point[1])
                            / max(ref_height, 1) * DINOV2_IMAGE_SIZE,
                        )
                    )

        results: List[Dict] = []

        def to_image(x: float, y: float) -> Tuple[float, float]:
            return (
                target_origin[0] + (x / DINOV2_IMAGE_SIZE) * crop_width,
                target_origin[1] + (y / DINOV2_IMAGE_SIZE) * crop_height,
            )

        for label, maps in maps_by_label.items():
            if label in pair_for_label or not maps:
                continue
            average = torch.stack(maps).mean(dim=0)
            x, y, score = self._subpixel_peak(average)
            if score < similarity_threshold:
                continue
            image_x, image_y = to_image(x, y)
            results.append({
                "label": label,
                "x": image_x,
                "y": image_y,
                "score": float(score),
                "votes": int(votes_by_label.get(label, 0)),
                "references": len(maps),
            })

        if pair_for_label:
            _major, side = object_axes(target_local)
            local_centre = polygon_centroid(target_local) or (0.0, 0.0)
            # ``to_image`` returns image coordinates, so the centre must be in
            # the same space or the sign test is shifted by the crop origin.
            centre = (
                local_centre[0] + target_origin[0],
                local_centre[1] + target_origin[1],
            )

            def projection(x: float, y: float) -> float:
                image_x, image_y = to_image(x, y)
                return (
                    (image_x - centre[0]) * side[0]
                    + (image_y - centre[1]) * side[1]
                )

            for left_label, right_label in pairs:
                if (
                    left_label not in maps_by_label
                    and right_label not in maps_by_label
                ):
                    continue
                key = (left_label, right_label)
                # Both eyes are the same visual class, so the pair is matched
                # as one map.  Per reference the two labels are combined with
                # ``max`` so an occluded eye cannot drag the other one down.
                combined: List[torch.Tensor] = []
                for current in maps_by_reference:
                    left_map = current.get(left_label)
                    right_map = current.get(right_label)
                    if left_map is None and right_map is None:
                        continue
                    if left_map is None:
                        combined.append(right_map)
                    elif right_map is None:
                        combined.append(left_map)
                    else:
                        combined.append(torch.maximum(left_map, right_map))
                if not combined:
                    continue

                separation = (
                    sum(separations[key]) / len(separations[key])
                    if separations[key]
                    else DINOV2_IMAGE_SIZE * self.PAIR_DEFAULT_SEPARATION
                )
                average = torch.stack(combined).mean(dim=0)
                peaks = self._top_peaks(
                    average, 2, separation * self.PAIR_SUPPRESS_FACTOR
                )
                peaks = [
                    peak for peak in peaks
                    if peak[2] >= similarity_threshold
                ]
                if not peaks:
                    continue

                # A frontal person's left eye appears on the image's right,
                # i.e. on the positive side of the object's axis.  Learn that
                # convention from the references rather than hard-coding it.
                learned = left_positive[key] + right_positive[key]
                left_is_positive = (
                    left_positive[key] >= right_positive[key]
                    if learned else True
                )
                positive_label = (
                    left_label if left_is_positive else right_label
                )
                negative_label = (
                    right_label if left_is_positive else left_label
                )

                def emit(x, y, score, label, collapsed):
                    image_x, image_y = to_image(x, y)
                    results.append({
                        "label": label,
                        "x": image_x,
                        "y": image_y,
                        "score": float(score),
                        "votes": int(votes_by_label.get(label, 0)),
                        "references": len(combined),
                        "pair": list(key),
                        "collapsed": bool(collapsed),
                    })

                if len(peaks) == 1:
                    x, y, score = peaks[0]
                    emit(
                        x, y, score,
                        positive_label if projection(x, y) >= 0
                        else negative_label,
                        True,
                    )
                    continue

                (x1, y1, s1), (x2, y2, s2) = peaks[0], peaks[1]
                # Both are in the 518px matching space, the same units as
                # ``separation``; mixing in crop pixels would flag every real
                # pair as collapsed.
                distance = math.hypot(x1 - x2, y1 - y2)
                if distance < separation * self.PAIR_COLLAPSE_FACTOR:
                    # Both peaks are the same eye.  Keep the stronger one and
                    # flag it instead of writing two stacked points.
                    x, y, score = peaks[0] if s1 >= s2 else peaks[1]
                    emit(
                        x, y, score,
                        positive_label if projection(x, y) >= 0
                        else negative_label,
                        True,
                    )
                    continue

                first_is_positive = projection(x1, y1) >= projection(x2, y2)
                emit(
                    x1, y1, s1,
                    positive_label if first_is_positive else negative_label,
                    False,
                )
                emit(
                    x2, y2, s2,
                    negative_label if first_is_positive else positive_label,
                    False,
                )

        if progress_callback is not None:
            progress_callback(100, f"Matched {len(results)} keypoint(s)")
        return results

    def keypoints_to_labelme(self, keypoints: List[Dict], image_width: int, image_height: int) -> List[Dict]:
        """Convert keypoints to LabelMe format."""
        shapes = []
        for i, kp in enumerate(keypoints):
            shapes.append({
                'label': kp.get('label', f'keypoint_{i}'),
                'points': [[kp['x'], kp['y']]],
                'group_id': None,
                'description': '',
                'shape_type': 'point',
                'flags': {},
                'mask': None
            })
        return shapes