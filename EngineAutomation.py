import os
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union, orient
from shapely.validation import make_valid
from stl import mesh
import pymeshlab
import build123d as bd
import json
from shapely.geometry import mapping
import math
from scipy.optimize import minimize
from shapely.geometry import MultiPolygon
import tkinter as tk
from tkinter import filedialog, simpledialog
import ctypes
from tkinter import filedialog, ttk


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

def slice_mesh_multi_plane_reflect(triangles, reflection_axis_value, num_planes=2):
    """
    Generates a specified number of slicing planes rotated evenly by (180 / num_planes)
    degrees around the horizontal X-axis, slices the mesh data, and returns a flat
    list ordered as: [profile_loops_1, reflected_loops_1, profile_loops_2, reflected_loops_2, ...]
    
    Parameters:
    -----------
    triangles : numpy.ndarray
        The centered mesh data array containing triangle vertices.
    reflection_axis_value : float
        The axis value (mirror datum position) passed to slice_mesh_and_reflect.
    num_planes : int
        The total number of slicing orientations to evaluate across a 180-degree arc.
        
    Returns:
    --------
    list
        A list of individual loop lists alternating between profile and reflected data.
    """
    unpacked_return_list = []
    
    # Calculate the step angle in radians based on the requested count
    angle_step_rad = np.pi / num_planes
    
    print(f"--- Radial Multi-Plane Processing Engine Active ---")
    print(f"-> Total slicing orientations requested: {num_planes}")
    print(f"-> Rotational step increment: {np.degrees(angle_step_rad):.2f}°")
    
    for i in range(num_planes):
        # Calculate current orientation angle
        current_angle = i * angle_step_rad
        
        # Calculate normal vector components revolving within the Y-Z plane around X
        ny = np.sin(current_angle)
        nz = np.cos(current_angle)
        plane_normal = [0.0, ny, nz]
        
        print(f"  -> Processing Plane {i+1}/{num_planes} at {np.degrees(current_angle):.1f}° | Normal vector: {plane_normal}")
        
        # Execute your existing mesh slicing and reflection utility function
        profile_loops, reflected_loops = slice_mesh_and_reflect(
            triangles=triangles,
            plane_normal=plane_normal,
            reflection_axis_value=reflection_axis_value
        )
        
        # Append the specific results in alternating order directly to the flat array list
        unpacked_return_list.append(profile_loops if profile_loops is not None else [])
        unpacked_return_list.append(reflected_loops if reflected_loops is not None else [])
            
    print(f"Successfully generated data stream list for {num_planes} planes!")
    return unpacked_return_list


# =====================================================================
# STEP 5: CALCULATE BOOLEAN INTERSECTION SHAPES
# =====================================================================

def calculate_loop_intersections(*polygon_sets):
    """
    Computes the geometric intersection sequentially across an arbitrary number of polygon sets.
    Treats every list item as an individual constraint, finding the absolute shared area 
    present simultaneously across ALL items (Intersection-of-Intersections).
    """
    if not polygon_sets:
        return []

    # --- UPDATED FOR INTERSECTION-OF-INTERSECTIONS ---
    # If a single list was passed, completely flatten it so every single loop 
    # (p_1, r_1, p_2, r_2...) acts as its own separate geometric filter layer
    if len(polygon_sets) == 1 and isinstance(polygon_sets[0], list):
        flat_list = polygon_sets[0]
        unpacked_layers = []
        for item in flat_list:
            if isinstance(item, list):
                unpacked_layers.append(item)  # Keep the sub-list of polygons intact as a layer
            else:
                unpacked_layers.append([item]) # Wrap a lone polygon in a list layer
        polygon_sets = tuple(unpacked_layers)
    # --------------------------------------------------

    merged_footprints = []

    # 1. Consolidate each input set into a single master geometric footprint
    for current_set in polygon_sets:
        valid_polys = []
        for poly in current_set:
            if not poly.is_empty and poly.geom_type in ['Polygon', 'MultiPolygon']:
                valid_polys.append(poly if poly.is_valid else poly.buffer(0))
        
        # If any single layer is empty, a global intersection is completely impossible
        if not valid_polys:
            return []
            
        merged_footprints.append(unary_union(valid_polys))

    # 2. Sequentially evaluate the intersection across all consolidated master footprints
    # (Intersection ∩ Intersection ∩ Intersection...)
    global_intersection = merged_footprints[0]
    
    for next_footprint in merged_footprints[1:]:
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

    # --- MINIMAL CHANGE ADDED HERE: Flatten the nested list structure cleanly ---
    if len(polygon_sets) == 1 and isinstance(polygon_sets[0], list):
        flat_list = polygon_sets[0]
        
        # Flatten all individual sub-lists of polygons into a single uniform set
        polygon_sets = ([poly for sub in flat_list for poly in (sub if isinstance(sub, list) else [sub])],)
    # --------------------------------------------------------------------------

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

def process_and_downsample_profiles(
    profile_shapes_tuple: tuple,  
    target_point_count: int = 50
) -> list[list[tuple[float, float]]]:
    """
    Takes profiles from an input tuple, fits a minimum enclosing n-polygon around them first,
    scales coordinates from Meters to Millimeters, and then slices the resulting n-polygon
    across the symmetric X-axis (Y>=0). Returns a list of filtered, closed point arrays.
    """


    # 1. Force counter-clockwise order directly on the input tuple shapes
    profile_shapes = tuple(orient(poly, sign=1.0) for poly in profile_shapes_tuple if not poly.is_empty)

    all_profiles_pts = []

    # 2. Process each input polygon
    for i, polygon in enumerate(profile_shapes):
        if polygon.is_empty:
            continue

        # Extract perimeter coordinates for the n-gon fitting loop
        x_coords, y_coords = polygon.exterior.xy
        
        # SCALE THE COMPONENT FIRST: Convert Meters -> Millimeters
        scaled_pts = [(x * 1000.0, y * 1000.0) for x, y in zip(x_coords, y_coords)]

        # Strip redundant closed end-point for distance tracking symmetry
        if len(scaled_pts) > 1 and scaled_pts[0] == scaled_pts[-1]:
            working_pts = scaled_pts[:-1]
        else:
            working_pts = list(scaled_pts)

        original_count = len(working_pts)
        print(f"Profile {i+1} -> Original vertex count (unclosed): {original_count}")

        # =====================================================================
        # STEP A: FIT THE MINIMUM ENCLOSING N-POLYGON (FIRST)
        # =====================================================================
        n = target_point_count
        if n < 3:
            n = 3  # Geometric minimum constraint

        temp_poly = Polygon(working_pts)
        hull = temp_poly.convex_hull

        if not hull.is_empty and hull.geom_type == 'Polygon':
            hull_coords = np.array(hull.exterior.coords)

            def compute_ngon_from_angles(angles):
                angles = np.sort(angles) % (2 * np.pi)
                cos_a, sin_a = np.cos(angles), np.sin(angles)
                
                # Project points to find outer bounding support limits
                projections = hull_coords[:, 0:1] * cos_a + hull_coords[:, 1:2] * sin_a
                distances = np.max(projections, axis=0)
                
                vertices = []
                for k in range(n):
                    next_k = (k + 1) % n
                    A = np.array([[cos_a[k], sin_a[k]], [cos_a[next_k], sin_a[next_k]]])
                    B = np.array([distances[k], distances[next_k]])
                    try:
                        vertex = np.linalg.solve(A, B)
                        vertices.append(tuple(vertex))
                    except np.linalg.linalg.LinAlgError:
                        return None
                return vertices

            def objective_function(angles):
                vertices = compute_ngon_from_angles(angles)
                if vertices is None:
                    return 1e10
                # Fast shoelace area formula evaluation
                xs = [v[0] for v in vertices]
                ys = [v[1] for v in vertices]
                return 0.5 * np.abs(np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1)))

            initial_angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
            res = minimize(objective_function, initial_angles, method='Nelder-Mead', options={'maxiter': 100})
            
            final_vertices = compute_ngon_from_angles(res.x)
            if final_vertices is None:
                final_vertices = compute_ngon_from_angles(initial_angles)
                
            fitted_ngon_poly = Polygon(final_vertices)
            print(f"   -> Successfully fitted minimum enclosing {n}-gon.")
        else:
            print(f"   -> Hull is degenerate. Falling back to original profile scaling.")
            fitted_ngon_poly = temp_poly

        # =====================================================================
        # STEP B: SLICE THE RESULTANT POLYGON ACROSS SYMMETRIC AXIS (SECOND)
        # =====================================================================
        # Dynamic horizontal framing for our slicing mask box
        x_min, _, x_max, _ = fitted_ngon_poly.bounds
        global_x_min = x_min - 100
        global_x_max = x_max + 100
        
        positive_y_box = Polygon([
            (global_x_min, 0.0),
            (global_x_max, 0.0),
            (global_x_max, 10000.0),
            (global_x_min, 10000.0)
        ])

        # Execute slicing intersection on the newly created n-gon
        sliced_polygon = fitted_ngon_poly.intersection(positive_y_box)
        
        if sliced_polygon.is_empty:
            continue

        # Process islands if slicing cleaved the geometry into separate pieces
        geoms = [sliced_polygon] if isinstance(sliced_polygon, Polygon) else sliced_polygon.geoms
        
        for j, geom in enumerate(geoms):
            if geom.is_empty or geom.geom_type != 'Polygon':
                continue
                
            working_pts = list(geom.exterior.coords)
            if len(working_pts) > 1 and working_pts[0] == working_pts[-1]:
                working_pts = working_pts[:-1]

            # Axis-Violation Repair: Enforce Y boundary edge floor safety
            working_pts = [(pt[0], max(0.0, pt[1])) for pt in working_pts]
            
            # Topology Repair: Clear overlapping or folded segments from axis clamping
            repaired_poly = Polygon(working_pts)
            if not repaired_poly.is_valid:
                repaired_poly = repaired_poly.buffer(0)
            
            if not repaired_poly.is_empty and repaired_poly.geom_type == 'Polygon':
                working_pts = list(repaired_poly.exterior.coords)
                if working_pts[0] == working_pts[-1] and len(working_pts) > 1:
                    working_pts = working_pts[:-1]
            
            # Re-close explicit sequence for Build123d ingestion engine
            filtered_pts = list(working_pts)
            filtered_pts.append(filtered_pts[0])

            if len(filtered_pts) < 4:  
                continue
                
            all_profiles_pts.append(filtered_pts)
            print(f"   -> Sliced Piece {j+1}: Cleanly sliced across symmetry axis. Final output vertices: {len(filtered_pts)}")
            
    return all_profiles_pts

def generate_revolved_step_from_points(
    downsampled_profiles_pts: list,  
    center_offset: list[float],
    output_filename: str = "clearance_zones.step"
):
    """
    Takes a pre-processed list of point sequences, builds sketch faces, revolves them 
    around the X-axis, shifts the final 3D compound asset, and exports a solid STEP file.
    """
    revolved_solids = []
    shift_vector = (-center_offset[0], -center_offset[1], -center_offset[2])

    for idx, filtered_pts in enumerate(downsampled_profiles_pts):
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
            print(f"Skipping profile item {idx+1} due to revolution error: {e}")

    if not revolved_solids:
        print("No valid 3D geometry was generated to export.")
        return

    # 5. Fuse all solids together into a single combined Compound structure
    combined_shape = bd.Compound(children=revolved_solids)
    
    # 6. SHIFT THE STEP BY THE OFFSET: Apply the 3D translation matrix
    combined_shape.locate(bd.Location(( center_offset[0]*1000, center_offset[1]*1000, center_offset[2]*1000 )))
    
    # 7. Final Validation Printout
    total_volume = combined_shape.volume
    print(f"\n--- Final STEP Volume Validation: {total_volume:.2f} mm³ ---")
    
    # 8. Export natively to STEP
    bd.export_step(combined_shape, output_filename)
    print(f"Successfully exported profile(s) to '{output_filename}' with shift {shift_vector}")

def isolate_constant_radius_polygons(polygons_list, target_radius, tolerance=0.0001):
    """
    Scans ordered perimeter points sequentially. Collects segments matching the 
    target radius tolerance window, and grounds them to the X-axis (Y=0) at their 
    horizontal entry and exit boundaries to form valid closed loop polygons.
    Includes a safeguard to ignore captured segments shorter than 2mm.
    """
    if not polygons_list:
        return []
        
    # 1. Combine inputs and find total horizontal span
    valid_inputs = [p if p.is_valid else p.buffer(0) for p in polygons_list if not p.is_empty]
    if not valid_inputs:
        return []
    combined_input = unary_union(valid_inputs)
    
    # Extract separate polygon shells if it's a MultiPolygon
    geoms = [combined_input] if combined_input.geom_type == 'Polygon' else combined_input.geoms
    
    polygon_results = []
    
    y_min = target_radius - tolerance
    y_max = target_radius + tolerance

    # 2. Scan every individual polygon island
    for geom in geoms:
        if geom.is_empty:
            continue
            
        # Shapely exterior coords are strictly ordered around the perimeter loop
        coords = list(geom.exterior.coords)
        
        current_segment = []
        in_tolerance_zone = False
        
        for pt in coords:
            x, y = pt[0], pt[1]
            
            # Check if this point falls inside our constant radius target window
            if y_min <= y <= y_max:
                if not in_tolerance_zone:
                    # TRANSITION: We just entered the target radius runway!
                    in_tolerance_zone = True
                current_segment.append((x, y))
            else:
                if in_tolerance_zone:
                    # TRANSITION: We just fell outside the target window!
                    in_tolerance_zone = False
                    
                    # Only process if we captured a meaningful line segment (at least 2 points)
                    if len(current_segment) >= 2:
                        # --- SAFEGUARD: Ignore segments where start and end are less than 2mm apart ---
                        p_start = current_segment[0]
                        p_end = current_segment[-1]
                        segment_length = math.sqrt((p_end[0] - p_start[0])**2 + (p_end[1] - p_start[1])**2)
                        
                        if segment_length >= 0.002:  # 0.002 meters = 2 mm
                            # Build the closed loop tracking clockwise/counter-clockwise order:
                            closed_loop_vertices = list(current_segment)
                            closed_loop_vertices.append((current_segment[-1][0], 0.0)) # Drop to X-axis at exit
                            closed_loop_vertices.append((current_segment[0][0], 0.0))  # Slide to entry X
                            closed_loop_vertices.append(current_segment[0])            # Re-close loop
                            
                            # Convert to a solid shape
                            new_poly = Polygon(closed_loop_vertices)
                            if new_poly.is_valid and new_poly.area > 1e-6:
                                polygon_results.append(new_poly)
                            
                    # Reset memory buffer for the next potential runway area on this shape
                    current_segment = []
                    
        # Catch-all: If the polygon ended while we were still inside a target zone
        if in_tolerance_zone and len(current_segment) >= 2:
            p_start = current_segment[0]
            p_end = current_segment[-1]
            segment_length = math.sqrt((p_end[0] - p_start[0])**2 + (p_end[1] - p_start[1])**2)
            
            if segment_length >= 0.002: # 2 mm check
                closed_loop_vertices = list(current_segment)
                closed_loop_vertices.extend([
                    (current_segment[-1][0], 0.0),
                    (current_segment[0][0], 0.0),
                    current_segment[0]
                ])
                new_poly = Polygon(closed_loop_vertices)
                if new_poly.is_valid and new_poly.area > 1e-6:
                    polygon_results.append(new_poly)

    return polygon_results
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

def show_unified_input_dialog():
    """Creates a single custom window to collect all configuration variables at once."""
    dialog = tk.Toplevel()
    dialog.title("Manual Input Datum Specifications")
    dialog.resizable(False, False)
    
    # Force this window to stay on top and capture focus
    dialog.grab_set()
    
    # Store output variables here
    results = {'cancelled': False}

    # Layout configurations using frames
    main_frame = ttk.Frame(dialog, padding="15 15 15 15")
    main_frame.grid(row=0, column=0, sticky=(tk.N, tk.W, tk.E, tk.S))

    # --- FIELD 1: Mesh Center Coordinate ---
    ttk.Label(main_frame, text="Physical Center Coordinate [X, Y, Z]:").grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 2))
    center_entry = ttk.Entry(main_frame, width=50)
    center_entry.insert(0, "0.0, 0.0, 0.0")
    center_entry.grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(0, 15))

    # --- FIELD 2: Number of Planes ---
    ttk.Label(main_frame, text="Cut Planes:").grid(row=2, column=0, sticky=tk.W, pady=(0, 2))
    planes_entry = ttk.Entry(main_frame, width=15)
    planes_entry.insert(0, "2")
    planes_entry.grid(row=3, column=0, sticky=tk.W, pady=(0, 15))

    # --- FIELD 3: Target Point Count ---
    ttk.Label(main_frame, text="N-Polygon Point Resolution (Min 3):").grid(row=4, column=0, sticky=tk.W, pady=(0, 2))
    points_entry = ttk.Entry(main_frame, width=15)
    points_entry.insert(0, "4")
    points_entry.grid(row=5, column=0, sticky=tk.W, pady=(0, 15))

    # --- FIELD 4: Offset ---
    ttk.Label(main_frame, text="Rotation Zone offset:").grid(row=6, column=0, sticky=tk.W, pady=(0, 2))
    offset_entry = ttk.Entry(main_frame, width=15)
    offset_entry.insert(0, "0.00001")
    offset_entry.grid(row=7, column=0, sticky=tk.W, pady=(0, 15))

    def on_submit():
        # 1. Parse Center Coordinate
        try:
            results['center'] = [float(val.strip()) for val in center_entry.get().split(",")]
        except ValueError:
            results['center'] = [0.0, 0.0, 0.0]

        # 2. Parse Number of Planes
        try:
            results['planes'] = max(1, min(64, int(planes_entry.get().strip())))
        except ValueError:
            results['planes'] = 2

        # 3. Parse Target Points
        try:
            results['points'] = max(3, int(points_entry.get().strip()))
        except ValueError:
            results['points'] = 4

        # 4. Parse Offset value
        try:
            results['offset'] = max(1e-6, float(offset_entry.get().strip()))
        except ValueError:
            results['offset'] = 1e-6

        dialog.destroy()

    def on_cancel():
        nonlocal results
        results = None # Erase the dictionary completely
        dialog.destroy()

    # Intercept standard window frame "X" button closure to trigger the cancel logic
    dialog.protocol("WM_DELETE_WINDOW", on_cancel)

    # Intercept standard window frame "X" button closure to trigger the cancel logic
    dialog.protocol("WM_DELETE_WINDOW", on_cancel)

    # --- NAVIGATION BUTTON INTERFACES (Row 4) ---
    # Submit Button placed on the left half of column space
    submit_btn = ttk.Button(main_frame, text="Run Pipeline", command=on_submit)
    submit_btn.grid(row=8, column=0, sticky=tk.W, pady=(15, 0))

    # Cancel Button placed on the right half of column space
    cancel_btn = ttk.Button(main_frame, text="Cancel", command=on_cancel)
    cancel_btn.grid(row=8, column=1, sticky=tk.E, pady=(15, 0))

    # Center the window over your screen
    dialog.update_idletasks()
    width = dialog.winfo_width()
    height = dialog.winfo_height()
    x = (dialog.winfo_screenwidth() // 2) - (width // 2)
    y = (dialog.winfo_screenheight() // 2) - (height // 2)
    dialog.geometry(f'{width}x{height}+{x}+{y}')

    # Wait until the user closes or submits the window
    dialog.wait_window()
    return results
# =====================================================================
# PIPELINE EXECUTION BLOCK
# =====================================================================

"""
if __name__ == "__main__":

    # -----------------------------------------------------------------
    # GUI INPUT INITIALIZATION
    # -----------------------------------------------------------------
    # Create a hidden Tkinter root window
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
    root = tk.Tk()
    root.withdraw()
    
    # 1. Select the STL File Target
    file_target = filedialog.askopenfilename(
        title="Select Input Mesh File",
        initialdir=os.getcwd(),
        filetypes=[("Mesh Files", "*.stl"), ("All Files", "*.*")]
    )
    
    # Exit gracefully if the user cancels the file browser selection
    if not file_target:
        print("File selection cancelled. Exiting execution.")
        exit()
        
    print(f"Selected target file: {file_target}")

    # 2. Prompt user for Manual Mesh Center
    # Default placeholder text makes it quick to press 'Enter' during testing
    default_center_str = "-0.3005199999996999, 0.204867812921, 0.290841460815"
    
    center_input_string = simpledialog.askstring(
        title="Manual Input Datum Specifications",
        prompt="Enter the physical center coordinate [X, Y, Z]\n(Separate values using commas):",
        initialvalue=default_center_str
    )
    
    # Parse the entered string back into a continuous list of floats
    if center_input_string:
        try:
            manual_mesh_center = [float(val.strip()) for val in center_input_string.split(",")]
        except ValueError:
            print("Error: Invalid number format entered. Falling back to default center coordinates.")
            manual_mesh_center = [-0.3005199999996999, 0.204867812921, 0.290841460815]
    else:
        print("No input provided. Falling back to default center coordinates.")
        manual_mesh_center = [-0.3005199999996999, 0.204867812921, 0.290841460815]

    print(f"Operational Mesh Translation Center Set To: {manual_mesh_center}")

    # Your downstream cutting plane and alignment offsets remain cleanly at 0.0
    input_z_cut_plane   = 0.0   
    input_mirror_axis   = 0.0   
    # -----------------------------------------------------------------
    
    # 1. Load raw triangle array from disk
    raw_mesh_data = load_mesh_data(file_target)
    
    # 2. Shift entire 3D data array relative to your target center input
    centered_mesh_data = shift_mesh_to_center(raw_mesh_data, target_center=manual_mesh_center)
    
    #file_target = "REC.stl"
    
    # -----------------------------------------------------------------
    # MANUAL INPUT DATUM SPECIFICATIONS
    # -----------------------------------------------------------------
    # Define the custom coordinate that represents the physical center of your part
    #manual_mesh_center  = [-0.3005199999996999, 0.204867812921, 0.290841460815] # Format: [X, Y, Z]
    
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

    loop_results_list = slice_mesh_multi_plane_reflect(
    triangles=centered_mesh_data,
    reflection_axis_value=input_mirror_axis,
    num_planes=4
    )

    # Unpack the list directly into your individual tracking variables


    # 4. Extract shared geometric intersection cores
    print("Calculating precise overlap intersection shapes...")
    overlapping_shapes = calculate_loop_intersections(loop_results_list)
    maximum_envelope   = calculate_loop_unions(loop_results_list)
    off_center_shapes = calculate_shape_difference(overlapping_shapes, maximum_envelope)
    connected_off_center = connect_reflected_asymmetries(off_center_shapes, 0.00001)
    inlets = isolate_constant_radius_polygons(overlapping_shapes, 0.01431, 0.0001)

    downsampled_pts_list_RZ = process_and_downsample_profiles(
    profile_shapes_tuple=connected_off_center,
    target_point_count=4
    )

    # 2. Run the Build123d 3D revolution and STEP file export pass
    generate_revolved_step_from_points(
        downsampled_profiles_pts=downsampled_pts_list_RZ,  
        center_offset=manual_mesh_center,  # Your original offset variable
        output_filename="RZ.step"
    )

    downsampled_pts_list_inlets = process_and_downsample_profiles(
    profile_shapes_tuple=inlets,
    target_point_count=4
    )

    generate_revolved_step_from_points(
        downsampled_profiles_pts=downsampled_pts_list_inlets,  
        center_offset=manual_mesh_center,  # Your original offset variable
        output_filename="inlets.step"
    )

    print(f"Total number of disconnected union shapes: {len(maximum_envelope)}")
    print(f" -> Found {len(overlapping_shapes)} discrete shared intersection zones.")
    print(f" -> Found {len(off_center_shapes)} off center shapes.")
    print(f" -> Found {len(inlets)} inlets.")

    
    # 5. Render final unified graphic output
# 2. Render dual-plot visualization grid
    plot_pipeline_results(
        intersect_shapes=inlets, # solid green 
        union_shapes=overlapping_shapes, # transparent pink 
        center_offset=input_mirror_axis,
        plot_title="Crankshaft XY-Plane Cross-Section Symmetrical Reduction",
        v_label="Y Position Deviation (mm)",
        Original_Profiles_1=loop_results_list[0],     
        Reflected_Profiles_1=loop_results_list[1],
        Original_Profiles_2=loop_results_list[-2],     
        Reflected_Profiles_2=loop_results_list[-1]     
    )
    """