import numpy as np
from skimage import morphology, measure, transform

def calculate_circularity(area, perimeter):
    """Formula: 4 * pi * Area / Perimeter^2"""
    if perimeter <= 0:
        return 0.0
    return (4.0 * np.pi * area) / (perimeter**2)

def filter_plaques(plaque_mask, intensity_image, scale, config_imaging):
    """
    Applies strict pathophysiological shape and size filters to separate real 
    amyloid-β plaques from single-pixel noise, border artifact lines, and elongated fibers.
    Classifies accepted plaques into discrete size bins defined in config.
    """
    min_area_um2 = config_imaging.get("MIN_SIZE_UM2", 15.0)
    shape_bounds = config_imaging.get("SHAPE_BOUNDS", {})
    min_solidity = shape_bounds.get("MIN_SOLIDITY", 0.85)
    max_eccentricity = shape_bounds.get("MAX_ECCENTRICITY", 0.90)
    min_circularity = shape_bounds.get("MIN_CIRCULARITY", 0.20)
    size_bins = config_imaging.get("SIZE_BINS", [("Small", 15.0, 50.0), ("Medium", 50.0, 150.0), ("Large", 150.0, 400.0), ("ExtraLarge", 400.0, float('inf'))])

    labeled = morphology.label(plaque_mask)
    regions = measure.regionprops(labeled, intensity_image=intensity_image)
    
    final_mask = np.zeros_like(plaque_mask, dtype=bool)
    h, w = plaque_mask.shape
    
    # Sizing and Count Bin Initializers dynamically from config
    bin_counts = {name: 0 for name, _, _ in size_bins}
    bin_areas = {name: 0.0 for name, _, _ in size_bins}
    
    accepted_areas = []
    accepted_intensities = []
    
    for r in regions:
        area_um2 = r.area * (scale**2)
        
        # 1. Minimum Size Check
        if area_um2 < min_area_um2:
            continue
            
        # 2. Shape Descriptor Checks
        circ = calculate_circularity(r.area, r.perimeter)
        if not (r.solidity > min_solidity and r.eccentricity < max_eccentricity and circ > min_circularity):
            continue
            
        # 3. Boundary / Border Exclusion
        touches_border = (r.bbox[0] == 0 or r.bbox[1] == 0 or r.bbox[2] == h or r.bbox[3] == w)
        if touches_border and r.eccentricity > 0.95:
            continue
            
        # Accept plaque
        final_mask[labeled == r.label] = True
        
        accepted_areas.append(area_um2)
        accepted_intensities.append(r.intensity_mean)
        
        # Binning Classification
        for name, lower, upper in size_bins:
            if lower <= area_um2 < upper:
                bin_counts[name] += 1
                bin_areas[name] += area_um2
                break
                
    mean_area = float(np.mean(accepted_areas)) if accepted_areas else 0.0
    max_area = float(np.max(accepted_areas)) if accepted_areas else 0.0
    mean_intensity = float(np.mean(accepted_intensities)) if accepted_intensities else 0.0
            
    return final_mask, bin_counts, bin_areas, mean_area, max_area, mean_intensity

def analyze_retinal_thickness(structure_mask, scale, thickness_step_um=10):
    """
    Computes retinal layer thickness via principal orientation rotational analysis.
    Rotates the retina along its major axis to stand vertically, then slices and
    measures standard boundary depths at regular spatial steps.
    """
    labeled = morphology.label(structure_mask)
    if labeled.max() == 0:
        return {"Mean_Thickness_um": 0.0, "Max_Thickness_um": 0.0}
        
    regions = measure.regionprops(labeled)
    if not regions:
        return {"Mean_Thickness_um": 0.0, "Max_Thickness_um": 0.0}
        
    # Rotate mask along principal axis to stand vertical
    prop = max(regions, key=lambda r: r.area)
    angle = np.degrees(prop.orientation)
    rot_angle = -angle if abs(angle) < 45.0 else -angle + 90.0
    rotated = transform.rotate(structure_mask, rot_angle, resize=True, order=0) > 0
    
    thick_vals = []
    px_step = max(1, int(thickness_step_um / scale))
    
    # Calculate column sums
    for x in range(0, rotated.shape[1], px_step):
        col_sum = np.sum(rotated[:, x])
        # Filter out minor tail artifacts less than 15 um thick
        if col_sum > (15.0 / scale):
            thick_vals.append(col_sum * scale)
            
    return {
        "Mean_Thickness_um": np.mean(thick_vals) if thick_vals else 0.0,
        "Max_Thickness_um": np.max(thick_vals) if thick_vals else 0.0
    }
