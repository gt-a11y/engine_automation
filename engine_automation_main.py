import os
import ctypes
import tkinter as tk
from tkinter import filedialog, simpledialog
import EngineAutomation as ea

if __name__ == "__main__":

    # -----------------------------------------------------------------
    # GUI INPUT INITIALIZATION
    # -----------------------------------------------------------------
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


    # Process configurations from the window
    config_inputs = ea.show_unified_input_dialog()
    if config_inputs is None:
        print("\n[INFO] Execution manually aborted by user. Shutting down pipeline completely.")
        import os
        os._exit(0) # Forces an instant kernel-level kill of the active script process
    manual_mesh_center = config_inputs.get('center')
    gui_num_planes     = config_inputs.get('planes')
    gui_target_pts     = config_inputs.get('points')
    gui_offset         = config_inputs.get('offset')

    print(f"Operational Mesh Translation Center Set To: {manual_mesh_center}")

    input_z_cut_plane   = 0.0   
    input_mirror_axis   = 0.0   
    # -----------------------------------------------------------------
    
    # 1. Load raw triangle array from disk
    raw_mesh_data = ea.load_mesh_data(file_target)
    
    # 2. Shift entire 3D data array relative to your target center input
    centered_mesh_data = ea.shift_mesh_to_center(raw_mesh_data, target_center=manual_mesh_center)
    
    print(f"\nProcessing slice (XY-Plane at Z = {input_z_cut_plane:.2f})...")

    loop_results_list = ea.slice_mesh_multi_plane_reflect(
        triangles=centered_mesh_data,
        reflection_axis_value=input_mirror_axis,
        num_planes=gui_num_planes
    )

    # 4. Extract shared geometric intersection cores
    print("Calculating precise overlap intersection shapes...")
    overlapping_shapes = ea.calculate_loop_intersections(loop_results_list)
    maximum_envelope   = ea.calculate_loop_unions(loop_results_list)
    off_center_shapes = ea.calculate_shape_difference(overlapping_shapes, maximum_envelope)
    connected_off_center = ea.connect_reflected_asymmetries(off_center_shapes, 0.00001)
    inlets = ea.isolate_constant_radius_polygons(overlapping_shapes, 0.0337465, 0.0001)

    downsampled_pts_list_RZ = ea.process_and_downsample_profiles(
        profile_shapes_tuple=connected_off_center,
        target_point_count=gui_target_pts
    )

    # 2. Run the Build123d 3D revolution and STEP file export pass
    ea.generate_revolved_step_from_points(
        downsampled_profiles_pts=downsampled_pts_list_RZ,  
        center_offset=manual_mesh_center,  
        output_filename="RZ.step"
    )

    downsampled_pts_list_inlets = ea.process_and_downsample_profiles(
        profile_shapes_tuple=inlets,
        target_point_count=gui_target_pts
    )

    ea.generate_revolved_step_from_points(
        downsampled_profiles_pts=downsampled_pts_list_inlets,  
        center_offset=manual_mesh_center,  
        output_filename="inlets.step"
    )

    print(f"Total number of disconnected union shapes: {len(maximum_envelope)}")
    print(f" -> Found {len(overlapping_shapes)} discrete shared intersection zones.")
    print(f" -> Found {len(off_center_shapes)} off center shapes.")
    print(f" -> Found {len(inlets)} inlets.")

    # 5. Render final unified graphic output
    ea.plot_pipeline_results(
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
  