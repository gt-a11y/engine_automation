import os
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union, orient
from shapely.validation import make_valid
from stl import mesh
import pymeshlab
import build123d as bd
import json
from shapely.geometry import mapping


# =====================================================================
# STEP 1: LOAD RAW MESH ONLY
# =====================================================================

def load_mesh_data(file_path):
    """Loads the STL file and returns raw triangle vectors."""
    print(f"Loading STL mesh from: {file_path}...")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not locate the mesh file at target path: '{file_path}'")
        
    try:
        stl_mesh = mesh.Mesh.from_file(file_path)
    except Exception as e:
        raise FileNotFoundError(f"Failed to decode STL structure. Error: {e}")
        
    triangles = stl_mesh.vectors
    print(f" -> Total Triangles Loaded: {len(triangles)}")
    return triangles


# =====================================================================
# NEW STEP: TRANSLATE MESH GEOMETRY TO ORIGIN (0,0,0)
# =====================================================================

def shift_mesh_to_center(triangles, target_center):
    """
    Shifts all 3D triangle vertices such that the input target_center 
    coordinate aligns perfectly at the global coordinate origin (0, 0, 0).
    
    Parameters:
    -----------
    triangles : np.array
        The raw shape (M, 3, 3) array from the STL mesh loader.
    target_center : list or tuple or np.array of 3 floats
        The [X, Y, Z] coordinate position you want to map to (0, 0, 0).
    """
    print(f"Shifting mesh vertices relative to target center datum: {target_center}...")
    center_vector = np.array(target_center, dtype=float)
    
    # Broadcast subtraction across all triangles and vertices simultaneously
    shifted_triangles = triangles - center_vector
    print(" -> Mesh successfully centered at origin (0, 0, 0).")
    return shifted_triangles


# =====================================================================
# STEP 3: INTERNAL STITCHING ENGINE (GRAPH THEORY PATH TRACER)
# =====================================================================

def _stitch_segments_to_loops(segments, snap_precision=4):
    """Chains unordered line segments together sequentially into watertight closed loops."""
    network_map = {}
    for p1, p2 in segments:
        k1 = (round(p1[0], snap_precision), round(p1[1], snap_precision))
        k2 = (round(p2[0], snap_precision), round(p2[1], snap_precision))
        if k1 not in network_map: network_map[k1] = []
        if k2 not in network_map: network_map[k2] = []
        network_map[k1].append(p2)
        network_map[k2].append(p1)

    closed_loops = []
    visited = set()

    for node_key in network_map.keys():
        if node_key in visited: continue
        current_contour = [np.array(node_key)]
        active_key = node_key
        
        while True:
            visited.add(active_key)
            neighbors = network_map[active_key]
            next_step = None
            for neighbor in neighbors:
                neighbor_key = (round(neighbor[0], snap_precision), round(neighbor[1], snap_precision))
                start_key = (round(current_contour[0][0], snap_precision), round(current_contour[0][1], snap_precision))
                if len(current_contour) > 2 and neighbor_key == start_key:
                    next_step = neighbor
                    break
                if neighbor_key not in visited:
                    next_step = neighbor
                    break
            if next_step is None: break
            
            current_contour.append(next_step)
            active_key = (round(next_step[0], snap_precision), round(next_step[1], snap_precision))
                
            if active_key == (round(current_contour[0][0], snap_precision), round(current_contour[0][1], snap_precision)):
                break
                
        if len(current_contour) > 3:
            closed_loops.append(np.array(current_contour))
            
    return closed_loops


# =====================================================================
# STEP 4: ARBITRARY PLANE SLICING WITH SPECIFIED REFLECTION AXIS
# =====================================================================

# =====================================================================
# STEP 4: ARBITRARY 3D PLANE CENTERLINE SLICING & LOCAL 2D PROJECTION
# =====================================================================

def slice_mesh_and_reflect(triangles, plane_normal, reflection_axis_value):
    """
    Slices centered 3D triangles along any arbitrary plane passing directly through 
    the origin (0,0,0) via its normal vector. Automatically projects and stitches
    the resulting intersection points directly into robust, valid Shapely Polygons.
    
    Parameters:
    -----------
    triangles : np.array
        The raw (M, 3, 3) centered mesh dataset.
    plane_normal : list or np.array of 3 floats
        The 3D normal vector defining the plane orientation.
    reflection_axis_value : float
        The local 2D vertical coordinate (V) to mirror across (typically 0.0).
        
    Returns:
    --------
    original_polys : list of shapely.geometry.Polygon
    mirrored_polys : list of shapely.geometry.Polygon
    """
    # 1. Normalize the input plane vector
    normal = np.array(plane_normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    
    # 2. Establish a local 2D coordinate system on the plane (Basis vectors U and V)
    u_axis = np.array([1.0, 0.0, 0.0])
    if np.abs(np.dot(normal, u_axis)) > 0.99:
        u_axis = np.array([0.0, 1.0, 0.0])
        
    u_axis = u_axis - np.dot(u_axis, normal) * normal
    u_axis = u_axis / np.linalg.norm(u_axis)
    v_axis = np.cross(normal, u_axis)

    raw_2d_segments = []

    # 3. Geometric Slicing Core via 3D Dot Product Plane Projection
    for tri in triangles:
        dists = np.dot(tri, normal)
        
        if (np.min(dists) <= 0 <= np.max(dists)) and not np.allclose(dists, 0):
            pts_3d = []
            
            for j in range(3):
                p1, p2 = tri[j], tri[(j + 1) % 3]
                d1, d2 = dists[j], dists[(j + 1) % 3]
                
                if (d1 <= 0 <= d2) or (d2 <= 0 <= d1):
                    if not np.isclose(d1, d2):
                        t = -d1 / (d2 - d1)
                        intersect_3d = p1 + t * (p2 - p1)
                        
                        u_coord = np.dot(intersect_3d, u_axis)
                        v_coord = np.dot(intersect_3d, v_axis)
                        pts_3d.append([u_coord, v_coord])
                        
            if len(pts_3d) >= 2:
                raw_2d_segments.append((pts_3d[0], pts_3d[1]))
                
    # 4. Chain the 2D projected segments into raw coordinate path loops
    original_loops = _stitch_segments_to_loops(raw_2d_segments)
    
    original_polys = []
    mirrored_polys = []
    
    # 5. Build, repair, and mirror the robust Shapely Polygon outputs directly
    for loop in original_loops:
        if len(loop) >= 3:
            # Create original Polygon and auto-repair any micro-topology issues
            poly_orig = Polygon(loop)
            if not poly_orig.is_valid:
                poly_orig = poly_orig.buffer(0)
            original_polys.append(poly_orig)
            
            # Create the mirrored loop coordinates
            mirrored_loop = loop.copy()
            mirrored_loop[:, 1] = 2.0 * reflection_axis_value - loop[:, 1]
            
            # Create mirrored Polygon and auto-repair
            poly_mirr = Polygon(mirrored_loop)
            if not poly_mirr.is_valid:
                poly_mirr = poly_mirr.buffer(0)
            mirrored_polys.append(poly_mirr)
        
    return original_polys, mirrored_polys


# =====================================================================
# STEP 5: CALCULATE BOOLEAN INTERSECTION SHAPES
# =====================================================================

def calculate_loop_intersections(*polygon_sets):
    """
    Computes the geometric intersection across an arbitrary number of polygon sets.
    Finds the common shared area simultaneously present in ALL provided sets.
    
    Parameters:
    -----------
    *polygon_sets : arbitrary number of lists containing shapely.geometry.Polygon 
                    (or direct iterable geometric collections/MultiPolygons)
        e.g., calculate_loop_intersections(orig_polys, mirr_polys)
    """
    if not polygon_sets:
        return []

    merged_footprints = []

    # 1. Consolidate each input set into a single master geometric footprint
    for current_set in polygon_sets:
        # Filter and validate that we are processing actual polygons/valid geometries
        valid_polys = []
        for poly in current_set:
            if not poly.is_empty and poly.geom_type in ['Polygon', 'MultiPolygon']:
                valid_polys.append(poly if poly.is_valid else poly.buffer(0))
        
        # If any input set contains no valid geometry, a global intersection is impossible
        if not valid_polys:
            return []
            
        # Fuse individual component islands in this set into a single continuous footprint layer
        merged_footprints.append(unary_union(valid_polys))

    # 2. Sequentially evaluate the intersection across all consolidated master footprints
    # Initialize the intersection buffer tracking with the first footprint layer
    global_intersection = merged_footprints[0]
    
    for next_footprint in merged_footprints[1:]:
        # Progressively clip down the surviving geometry by intersecting with the next footprint
        global_intersection = global_intersection.intersection(next_footprint)
        
        # Apply the micron-scale expand/contract filter pass to heal floating-point alignment gaps
        global_intersection = global_intersection.buffer(0.001).buffer(-0.001)
        
        if global_intersection.is_empty:
            return []

    # 3. Flatten the final geometric output back into a standard list of clean, standalone Polygons
    intersection_shapes = []
    if not global_intersection.is_empty:
        if global_intersection.geom_type == 'Polygon':
            intersection_shapes.append(global_intersection)
        elif global_intersection.geom_type in ['MultiPolygon', 'GeometryCollection']:
            for geom in global_intersection.geoms:
                if geom.geom_type == 'Polygon':
                    intersection_shapes.append(geom)
                    
    return intersection_shapes



def calculate_loop_unions(*polygon_sets):
    """
    Computes the geometric union across an arbitrary number of polygon sets.
    Fuses all areas from all provided sets together into unified master footprints.
    
    Parameters:
    -----------
    *polygon_sets : arbitrary number of lists containing shapely.geometry.Polygon
                    (or direct iterable geometric collections/MultiPolygons)
        e.g., calculate_loop_unions(orig_polys, mirr_polys)
    """
    if not polygon_sets:
        return []

    all_polygons = []

    # 1. Collect and validate every single polygon from all provided sets
    for current_set in polygon_sets:
        for poly in current_set:
            # Verify the item is a non-empty, valid polygon region
            if not poly.is_empty and poly.geom_type in ['Polygon', 'MultiPolygon']:
                # Auto-repair micro-topology or self-intersections on the fly
                all_polygons.append(poly if poly.is_valid else poly.buffer(0))
                
    if not all_polygons:
        return []

    # 2. Execute a global union operation to smash all shapes into a single master footprint
    # We include a clean/snap pass to heal tiny alignment cracks between edge boundaries
    global_union = unary_union(all_polygons)
    global_union = global_union.buffer(0.001).buffer(-0.001)

    # 3. Flatten the unified output down into an iterable list of clean polygons
    union_shapes = []
    if not global_union.is_empty:
        if global_union.geom_type == 'Polygon':
            union_shapes.append(global_union)
        elif global_union.geom_type in ['MultiPolygon', 'GeometryCollection']:
            for geom in global_union.geoms:
                if geom.geom_type == 'Polygon':
                    union_shapes.append(geom)
                    
    return union_shapes

def calculate_shape_difference(intersect_shapes, union_shapes):
    """
    Computes the geometric difference between the union envelope and the 
    intersection core (Union - Intersection). This isolates the non-symmetrical 
    material deviations while completely filtering out edge alignment slivers.
    """
    # 1. Handle empty edge cases immediately
    if not union_shapes:
        return []
    if not intersect_shapes:
        return union_shapes

    # 2. Consolidate both inputs into unified master footprints
    valid_unions = [u if u.is_valid else u.buffer(0) for u in union_shapes if not u.is_empty]
    valid_intersects = [i if i.is_valid else i.buffer(0) for i in intersect_shapes if not i.is_empty]
    
    master_union = unary_union(valid_unions)
    master_intersect = unary_union(valid_intersects)

    # 3. FIX: Micro-expand the subtraction tool to swallow boundary rounding errors
    # Expanding the tool by 1.5 microns ensures it completely covers and deletes 
    # any tiny floating-point boundary mismatches along the shared walls.
    subtraction_tool = master_intersect.buffer(0.001)
    

    # Execute the subtraction: Union - (Intersection + Micro-Buffer)
    global_difference = master_union.difference(subtraction_tool)
    
    # Clean and heal the remaining independent deviation shapes
    global_difference = global_difference.buffer(0.0001).buffer(-0.0001)

    # 4. Flatten the final geometric output back into a standard list of clean Polygons
    difference_shapes = []
    if not global_difference.is_empty:
        if global_difference.geom_type == 'Polygon':
            difference_shapes.append(global_difference)
        elif global_difference.geom_type in ['MultiPolygon', 'GeometryCollection']:
            for geom in global_difference.geoms:
                if geom.geom_type == 'Polygon':
                    # Only keep deviations that have actual physical meaning 
                    # (Filter out any sub-micron artifacts that survived)
                    if geom.area > 0.00001:
                        difference_shapes.append(geom)
                    
    return difference_shapes

def connect_reflected_asymmetries(difference_shapes, offset_mm):
    """
    Takes off-center deviation shapes, projects them exclusively radially 
    inward until they touch the crankshaft centerline axis (Y=0), and then
    applies a parallel safety offset boundary expansion.
    
    Parameters:
    -----------
    difference_shapes : list of shapely.geometry.Polygon
        The asymmetry shapes from calculate_shape_difference.
    offset_mm : float
        The distance in millimeters to inflate/pad the final shapes.
        
    Returns:
    --------
    offset_shapes : list of shapely.geometry.Polygon
    """
    if not difference_shapes:
        return []

    inward_extended_shapes = []

    # 1. Process each disconnected error island independently
    for poly in difference_shapes:
        if poly.is_empty:
            continue
            
        # Extract the exact 2D coordinate boundary path of this island
        x_pts, y_pts = np.array(poly.exterior.xy)
        
        inward_vertices = []
        for x, y in zip(x_pts, y_pts):
            # Keep the original point (preserves the true outer boundary shape)
            inward_vertices.append([x, y])
            
            # Add a corresponding point directly on the centerline axis (Y=0)
            inward_vertices.append([x, 0.0])
            
        # The convex hull connects the outer edge profile straight down to the center axis
        extended_island = Polygon(inward_vertices).convex_hull
        
        if not extended_island.is_empty:
            valid_island = extended_island if extended_island.is_valid else extended_island.buffer(0)
            inward_extended_shapes.append(valid_island)

    # 2. Apply the parallel safety offset buffer to the completed inward shapes
    offset_shapes = []
    for inward_poly in inward_extended_shapes:
        if offset_mm > 0:
            # Standard parallel buffer expands all outer walls equally
            padded_poly = inward_poly.buffer(offset_mm)
            offset_shapes.append(padded_poly if padded_poly.is_valid else padded_poly.buffer(0))
        else:
            offset_shapes.append(inward_poly)

    # 3. Consolidate any overlapping boundaries into unified master zones
    return calculate_loop_unions(offset_shapes)

def export_profiles_to_revolved_step(
    profile_shapes_tuple: tuple,  
    center_offset: list[float],
    target_point_count: int = 50,  
    output_filename: str = "clearance_zones.step"
):
    """
    Takes profiles from an input tuple, slices them at Y=0, scales coordinates from 
    Meters to Millimeters, downsamples points to an exact target count by eliminating 
    the closest adjacent vertices, revolves them around the X-axis, shifts the 
    final 3D compound, and exports a solid STEP file.
    """
    # 1. Force counter-clockwise order directly on the input tuple shapes
    profile_shapes = tuple(orient(poly, sign=1.0) for poly in profile_shapes_tuple if not poly.is_empty)

    revolved_solids = []

    # 3. Find total horizontal span to create a safe slicing bounding box
    all_x = []
    for poly in profile_shapes:
        if not poly.is_empty:
            x_min, _, x_max, _ = poly.bounds
            all_x.extend([x_min, x_max])

    # Define a safe bounding box covering ONLY the positive Y domain
    global_x_min = min(all_x) - 100 if all_x else -1000
    global_x_max = max(all_x) + 100 if all_x else 1000
    
    # --- CHANGED HERE: Creating the bounding box via standard Polygon corner vertices instead of sg.box ---
    positive_y_box = Polygon([
        (global_x_min, 0.0),
        (global_x_max, 0.0),
        (global_x_max, 10000.0),
        (global_x_min, 10000.0)
    ])

    # 4. Slice, scale, filter, and revolve each polygon
    for i, polygon in enumerate(profile_shapes):
        if polygon.is_empty:
            continue
            
        # Intersection logic: Only keep the portion of the polygon inside the positive box
        sliced_polygon = polygon.intersection(positive_y_box)
        
        if sliced_polygon.is_empty:
            continue

        # Handle both single Polygons and MultiPolygons if slicing broke it into separate islands
        geoms = [sliced_polygon] if isinstance(sliced_polygon, Polygon) else sliced_polygon.geoms
        
        for j, geom in enumerate(geoms):
            x_coords, y_coords = geom.exterior.xy
            
            # SCALE THE COMPONENT: Convert Meters -> Millimeters
            scaled_pts = [(x * 1000.0, y * 1000.0) for x, y in zip(x_coords, y_coords)]

            # If the loop is already closed, remove the redundant duplicate end point temporarily 
            # to prevent distance calculations from breaking on zero-length gaps.
            if len(scaled_pts) > 1 and scaled_pts[0] == scaled_pts[-1]:
                working_pts = scaled_pts[:-1]
            else:
                working_pts = list(scaled_pts)

            original_count = len(working_pts)
            print(f"Profile {i+1}_{j+1} -> Original vertex count (unclosed): {original_count}")

            # --- NEW DOWNSAMPLING STRATEGY: Greedy Closest-Pair Elimination ---
            if original_count > target_point_count and target_point_count >= 3:
                while len(working_pts) > target_point_count:
                    min_dist = float('inf')
                    idx_to_remove = -1
                    num_pts = len(working_pts)
                    
                    for k in range(num_pts):
                        p1 = working_pts[k]
                        p2 = working_pts[(k + 1) % num_pts] 
                        dist = (p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 
                        
                        if dist < min_dist:
                            min_dist = dist
                            idx_to_remove = (k + 1) % num_pts 
                    
                    if idx_to_remove != -1:
                        working_pts.pop(idx_to_remove)
                
                print(f"   -> Successfully downsampled to target count: {len(working_pts)}")
            elif original_count <= target_point_count:
                print(f"   -> Profile already has fewer or equal points ({original_count}) than target ({target_point_count}). No points removed.")

            # Re-close the polygon sequence explicitly for Build123d
            filtered_pts = list(working_pts)
            filtered_pts.append(filtered_pts[0])

            if len(filtered_pts) < 4:  
                continue

            try:
                # Create the 2D CAD profile face out of real-world millimeter points
                with bd.BuildSketch(bd.Plane.XY) as profile:
                    with bd.BuildLine():
                        bd.Polyline(*filtered_pts)
                    bd.make_face()
                
                # Revolve the clean face 360 degrees around the X-Axis
                with bd.BuildPart() as revolved_part:
                    bd.revolve(profiles=profile.sketch, axis=bd.Axis.X, revolution_arc=360)
                
                revolved_solids.append(revolved_part.part)
                
            except Exception as e:
                print(f"Skipping profile {i+1}_{j+1} component due to revolution error: {e}")

    if not revolved_solids:
        print("No valid 3D geometry was generated to export.")
        return

    # 5. Fuse all solids together into a single combined Compound structure
    combined_shape = bd.Compound(children=revolved_solids)
    
    # 6. SHIFT THE STEP BY THE OFFSET: Apply the 3D translation matrix
    shift_vector = (-center_offset[0], -center_offset[1], -center_offset[2])
    combined_shape.locate(bd.Location(( center_offset[0]*1000, center_offset[1]*1000, center_offset[2]*1000 )))
    
    # 7. Final Validation Printout
    total_volume = combined_shape.volume
    print(f"\n--- Final STEP Volume Validation: {total_volume:.2f} mm³ ---")
    
    # 8. Export natively to STEP
    bd.export_step(combined_shape, output_filename)
    print(f"Successfully exported profile(s) to '{output_filename}' with shift {shift_vector}")
# STEP 6: MATPLOTLIB ENGINE WITH INTERSECTION OVERLAY
# =====================================================================

# =====================================================================
# STEP 6: TRULY ARBITRARY MULTI-SET VISUALIZATION ENGINE
# =====================================================================

# =====================================================================
# STEP 6: DUAL-PLOT MULTI-SET VISUALIZATION ENGINE (WORKSPACE VS TOPO)
# =====================================================================

def plot_pipeline_results(intersect_shapes, union_shapes, center_offset=0.0, 
                          plot_title="Profile Topological Analysis Workspace", 
                          v_label="Radial Deviation (mm)", **polygon_sets):
    """
    Plots an arbitrary number of input Polygon sets in the top graph, and isolates
    the combined topological Union and Intersection shapes in the bottom graph.
    
    Parameters:
    -----------
    intersect_shapes : list of shapely.geometry.Polygon
        The shared core shapes generated from calculate_loop_intersections.
    union_shapes : list of shapely.geometry.Polygon
        The global outer boundary shapes generated from calculate_loop_unions.
    center_offset : float
        The datum baseline offset to subtract for plot alignment (typically 0.0).
    plot_title : str
        Custom master title for the Matplotlib figure window.
    v_label : str
        Custom string label for the vertical axis (e.g., "Y Position (mm)").
    **polygon_sets : arbitrary keyword arguments of Polygon lists
        e.g., plot_pipeline_results(cores, envelopes, 0.0, Original=orig_polys, Mirrored=mirr_polys)
    """
    # Create two separate subplots stacked vertically, sharing the same X-axis length
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12), sharex=True)
    
    # -----------------------------------------------------------------
    # PLOT 1: ALL RAW INPUT POLYGONS AND REFLECTIONS
    # -----------------------------------------------------------------
    ax1.axhline(0, color="red", linestyle="-.", linewidth=1.2, label="Input Reflection Axis Horizon")
    
    cmap = plt.colormaps.get_cmap("Set1")
    for set_idx, (set_name, poly_list) in enumerate(polygon_sets.items()):
        color_rgba = cmap(set_idx % 9)
        clean_label = set_name.replace("_", " ").title()
        
        for idx, poly in enumerate(poly_list):
            if poly.is_empty:
                continue
            # Extract 2D boundary coordinates directly from the Shapely Polygon
            x_pts, y_pts = poly.exterior.xy
            y_pts_normalized = np.array(y_pts) - center_offset
            
            current_label = clean_label if idx == 0 else ""
            ax1.fill(x_pts, y_pts_normalized, 
                     color=color_rgba, edgecolor="black", linewidth=0.8, alpha=0.3, 
                     label=current_label)
            
    ax1.set_title("1. Input Geometry Workspace (All Profiles & Reflections)", fontsize=12, fontweight="bold")
    ax1.set_ylabel(v_label, fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.set_aspect('equal', adjustable='datalim')
    ax1.legend(loc="upper right", framealpha=0.9)


    # -----------------------------------------------------------------
    # PLOT 2: THE INTERSECTION AND UNION TOGETHER
    # -----------------------------------------------------------------
    ax2.axhline(0, color="red", linestyle="-.", linewidth=1.2, label="Input Reflection Axis Horizon")
    
    # Render Union Shapes as the outer boundary container
    for idx, poly in enumerate(union_shapes):
        if poly.is_empty:
            continue
        x_pts, y_pts = poly.exterior.xy
        y_pts_normalized = np.array(y_pts) - center_offset
        ax2.fill(x_pts, y_pts_normalized, color="purple", edgecolor="purple", linestyle="--",
                 linewidth=1, alpha=0.15, label="Maximum Union Envelope" if idx == 0 else "")
        # Draw a crisper dashed line border
        ax2.plot(x_pts, y_pts_normalized, color="purple", linestyle="--", linewidth=1.5)

    # Render Solid Intersection Shapes layered right on top
    for idx, poly in enumerate(intersect_shapes):
        if poly.is_empty:
            continue
        x_pts, y_pts = poly.exterior.xy
        y_pts_normalized = np.array(y_pts) - center_offset
        ax2.fill(x_pts, y_pts_normalized, color="forestgreen", edgecolor="darkgreen", 
                 linewidth=1.8, alpha=0.8, label="Intersection Core" if idx == 0 else "")

    ax2.set_title("2. Topological Reduction Output (Union ∪ Intersection)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("X Position along Shaft Length (mm)", fontsize=11)
    ax2.set_ylabel(v_label, fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.set_aspect('equal', adjustable='datalim')
    ax2.legend(loc="upper right", framealpha=0.9)


    # Master formatting across the full window layout
    plt.suptitle(plot_title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()

# =====================================================================
# PIPELINE EXECUTION BLOCK
# =====================================================================
if __name__ == "__main__":
    
    file_target = "LEC.stl"
    
    # -----------------------------------------------------------------
    # MANUAL INPUT DATUM SPECIFICATIONS
    # -----------------------------------------------------------------
    # Define the custom coordinate that represents the physical center of your part
    manual_mesh_center  = [-0.335920000000075, -0.204867812921, 0.290841460815] # Format: [X, Y, Z]
    
    # Since the mesh gets translated to (0,0,0) relative to the center above,
    # your downstream cutting plane and alignment offsets can remain cleanly at 0.0
    input_z_cut_plane   = 0.0   
    input_mirror_axis   = 0.0   
    # -----------------------------------------------------------------
    
    # 1. Load raw triangle array from disk
    raw_mesh_data = load_mesh_data(file_target)
    
    # 2. Shift entire 3D data array relative to your target center input
    centered_mesh_data = shift_mesh_to_center(raw_mesh_data, target_center=manual_mesh_center)
    
    print(f"\nProcessing slice (XY-Plane at Z = {input_z_cut_plane:.2f})...")
    
    # 3. Extract original and reflected loops from the shifted data matrix
    profile_loops_1, reflected_loops_1 = slice_mesh_and_reflect(
        triangles=centered_mesh_data, 
        plane_normal=[0.0, 0.0, 1.0],      # Normal vector replacing slice_axis='Z'
        reflection_axis_value=input_mirror_axis
    )

    profile_loops_2, reflected_loops_2 = slice_mesh_and_reflect(
        triangles=centered_mesh_data, 
        plane_normal=[0.0, 1.0, 0.0],      # Normal vector replacing slice_axis='Z'
        reflection_axis_value=input_mirror_axis
    )
    
    # 4. Extract shared geometric intersection cores
    print("Calculating precise overlap intersection shapes...")
    overlapping_shapes = calculate_loop_intersections(profile_loops_1, reflected_loops_1, profile_loops_2, reflected_loops_2)
    maximum_envelope   = calculate_loop_unions(profile_loops_1, reflected_loops_1, profile_loops_2, reflected_loops_2)
    off_center_shapes = calculate_shape_difference(overlapping_shapes, maximum_envelope)
    connected_off_center = connect_reflected_asymmetries(off_center_shapes, 0.002)
    export_profiles_to_revolved_step(
    profile_shapes_tuple=connected_off_center,
    center_offset=manual_mesh_center,  # Your original offset variable
    target_point_count = 15,
    output_filename="asymmetric_machining_zones.step"
    )
    print(f"Total number of disconnected union shapes: {len(maximum_envelope)}")
    print(f" -> Found {len(overlapping_shapes)} discrete shared intersection zones.")
    print(f" -> Found {len(off_center_shapes)} off center shapes.")
    # Assuming profile_shapes is a tuple of Polygons
    geojson_data = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": mapping(poly), "properties": {"id": i}}
            for i, poly in enumerate(connected_off_center)
        ]
    }

    with open("profile_shapes.geojson", "w") as f:
        json.dump(geojson_data, f)
    
    # 5. Render final unified graphic output
# 2. Render dual-plot visualization grid
    plot_pipeline_results(
        intersect_shapes=off_center_shapes, # solid green 
        union_shapes=connected_off_center, # transparent pink 
        center_offset=input_mirror_axis,
        plot_title="Crankshaft XY-Plane Cross-Section Symmetrical Reduction",
        v_label="Y Position Deviation (mm)",
        Original_Profiles_1=profile_loops_1,     
        Reflected_Profiles_1=reflected_loops_1,
        Original_Profiles_2=profile_loops_2,     
        Reflected_Profiles_2=reflected_loops_2     
    )