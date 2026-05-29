import pyvista as pv
import numpy as np

def create_ubeam_profile(width=60.0, height=60.0, thickness=2.0, inner_radius=2.0):
    """Generates the 2D profile and returns the YZ coordinates of the fold lines."""
    outer_radius = inner_radius + thickness
    points = []
    
    fold_yz = [
        [-width/2 + outer_radius, -height/2], [-width/2, -height/2 + outer_radius],
        [width/2 - outer_radius, -height/2],  [width/2, -height/2 + outer_radius],
        [width/2 - thickness, -height/2 + thickness + inner_radius],
        [width/2 - thickness - inner_radius, -height/2 + thickness],
        [-width/2 + thickness, -height/2 + thickness + inner_radius],
        [-width/2 + thickness + inner_radius, -height/2 + thickness],
    ]
    
    points.append([0, -width/2, height/2])
    out_center_l = [0, -width/2 + outer_radius, -height/2 + outer_radius]
    for theta in np.linspace(np.pi, 1.5 * np.pi, 10):
        points.append([0, out_center_l[1] + outer_radius * np.cos(theta), out_center_l[2] + outer_radius * np.sin(theta)])
    out_center_r = [0, width/2 - outer_radius, -height/2 + outer_radius]
    for theta in np.linspace(1.5 * np.pi, 2 * np.pi, 10):
        points.append([0, out_center_r[1] + outer_radius * np.cos(theta), out_center_r[2] + outer_radius * np.sin(theta)])
    points.append([0, width/2, height/2])
    points.append([0, width/2 - thickness, height/2])
    in_center_r = [0, width/2 - thickness - inner_radius, -height/2 + thickness + inner_radius]
    for theta in np.linspace(0, -np.pi/2, 10):
        points.append([0, in_center_r[1] + inner_radius * np.cos(theta), in_center_r[2] + inner_radius * np.sin(theta)])
    in_center_l = [0, -width/2 + thickness + inner_radius, -height/2 + thickness + inner_radius]
    for theta in np.linspace(-np.pi/2, -np.pi, 10):
        points.append([0, in_center_l[1] + inner_radius * np.cos(theta), in_center_l[2] + inner_radius * np.sin(theta)])
    points.append([0, -width/2 + thickness, height/2])
    
    profile = pv.PolyData(np.array(points), faces=[len(points)] + list(range(len(points))))
    return profile.triangulate(), fold_yz

def generate_fold_lines_mesh(fold_yz, length):
    """Creates 3D line segments running from X=0 to X=length at the fold positions."""
    lines_mesh = pv.PolyData()
    for y, z in fold_yz:
        start_pt = [0, y, z]
        end_pt = [length, y, z]
        line = pv.Line(start_pt, end_pt)
        lines_mesh = lines_mesh.merge(line)
    return lines_mesh

# --- CONFIGURATION & PACKING SEQUENCE ---
W = 60.0
H = 60.0  # Height of the U-beam, needed for rotation adjustment
T = 2.0  # Thickness of the beam, needed for rotation adjustment
# Define the order and length of the beams to be packed
beam_lengths = [300, 450, 300, 500, 400,500, 350, 450, 300, 400, 350, 500, 300, 450, 400, 500] # Example lengths for 16 beams

# --- INITIALIZE PLOTTER ---
pl = pv.Plotter()
pl.background_color = "white"
pl.add_floor(color="lightgray", line_width=1) # The requested floor base
pl.hide_axes()

# Generate the base 2D metadata
ubeam_profile, fold_locations = create_ubeam_profile(width=W, height=H, thickness=T, inner_radius=T)

# This list will store tuples of (solid_actor, edge_actor, fold_actor) for each beam
beam_actors = []

# Pre-build all beams and offset them in the negative Y direction sequentially
current_y_offset = 0.0
current_z_offset = 0.0

for i, length in enumerate(sorted(beam_lengths, reverse=True)):
    # 1. Extrude unique length
    ubeam_3d = ubeam_profile.extrude([length, 0, 0], capping=True)
    edges = ubeam_3d.extract_feature_edges(boundary_edges=True, feature_edges=True, manifold_edges=False)
    fold_lines = generate_fold_lines_mesh(fold_locations, length)
    
    # Check if this is an even beam (index 1, 3, 5...) to flip it upside down
    if (i+1) % 2 == 0:
        # Rotate 180 degrees around the X-axis (1, 0, 0) passing through the origin
        ubeam_3d.rotate_x(180, point=[0, 0, 0], inplace=True)
        edges.rotate_x(180, point=[0, 0, 0], inplace=True)
        fold_lines.rotate_x(180, point=[0, 0, 0], inplace=True)
        
        # When flipped, the open legs point down, meaning it sits nested inside the previous one.
        # Shift it by half a width to align, then slide it into the previous beam by only the thickness
        shift_y = current_y_offset
        shift_z = current_z_offset + T
        
        # Update the offset tracking for the NEXT beam. 
        # Since this one was nested inside the previous space, we only advanced by the thickness.
        current_y_offset -= W

        # After every 8 beams (4 pairs), we need to reset the Y offset and move up in Z to start a new layer of beams
        if (i+1) % 8 == 0:
            current_y_offset = 0
            current_z_offset += H + T
    else:
        # Standard right-side-up beam logic
        shift_y = current_y_offset
        shift_z = current_z_offset
        # Update the offset tracking for the NEXT beam by a full width
        current_y_offset -= T
    
    # 2. Apply the calculated translation
    ubeam_3d.translate([0, shift_y, shift_z], inplace=True)
    edges.translate([0, shift_y, shift_z], inplace=True)
    fold_lines.translate([0, shift_y, shift_z], inplace=True)
    
    # 3. Add to scene normally
    a_solid = pl.add_mesh(ubeam_3d, color="lightgray", show_edges=False, ambient=0.3)
    a_edges = pl.add_mesh(edges, color="black", line_width=2)
    a_folds = pl.add_mesh(fold_lines, color="black", line_width=0.75)
    
    # 4. Hide them immediately after creation via the actor properties
    a_solid.SetVisibility(False)
    a_edges.SetVisibility(False)
    a_folds.SetVisibility(False)
    
    beam_actors.append((a_solid, a_edges, a_folds))

# --- INTERACTIVE KEY LOGIC ---
# Tracks the current state (number of visible beams)
state = {"current_index": 0}

# --- CONFIGURATION ---
# We convert strings to clean float RGB tuples like (0.83, 0.83, 0.83) right here
STANDARD_RGB = pv.Color("lightgray").float_rgb
CURRENT_RGB = pv.Color("orange").float_rgb

def next_beam():
    idx = state["current_index"]
    if idx < len(beam_actors):
        # 1. If there was a previous "current" beam, revert it to standard gray
        if idx > 0:
            beam_actors[idx - 1][0].GetProperty().SetColor(STANDARD_RGB)
        # 2. Make the new beam visible
        for actor in beam_actors[idx]:
            actor.SetVisibility(True)
        # 3. Change its solid body (index 0) to the current color
        beam_actors[idx][0].GetProperty().SetColor(CURRENT_RGB)
        state["current_index"] += 1
        pl.render()
        reset_to_iso_view()

def previous_beam():
    idx = state["current_index"]
    if idx > 0:
        state["current_index"] -= 1
        current_idx = state["current_index"]
        # 1. Hide the beam we are stepping back from
        for actor in beam_actors[current_idx]:
            actor.SetVisibility(False)
        # 2. If there is still a beam left behind it, make THAT one the new "current" color
        if current_idx > 0:
            beam_actors[current_idx - 1][0].GetProperty().SetColor(CURRENT_RGB)
        pl.render()
        reset_to_iso_view()

def reset_to_iso_view():
    """Resets the camera to a standard isometric view that encompasses all visible beams."""
    # 1. Reset the camera zoom to frame all currently visible actors perfectly
    pl.reset_camera()
    
    # 2. Force the camera to a classic isometric viewpoint looking down at the origin
    # [1, -1, 1] points the camera from the Front-Right-Top position looking toward (0,0,0)
    pl.camera_position = 'iso' 
    
    # 3. Refresh the viewport
    pl.render()

# Bind the Left and Right arrow keys
pl.add_key_event("Right", next_beam)
pl.add_key_event("Left", previous_beam)

# Add instructional text to user interface
pl.add_text("Use LEFT / RIGHT arrows to simulate packaging", position="upper_left", color="black", font_size=10)

idx = state["current_index"]
if idx < len(beam_actors):
    # Make the solid body, CAD edges, and fold lines visible
    for actor in beam_actors[idx]:
        actor.SetVisibility(True)
    state["current_index"] += 1
    pl.render() # Refresh view
reset_to_iso_view()

# Open window
pl.show()