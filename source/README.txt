PHOTO-DERIVED BALL-JOINTED DOLL PROTOTYPE

This is an experimental 300 mm tall, fifteen-part doll generated from the supplied photograph, not a proven production BJD. The renders are of the actual exported geometry, not image-generation illustrations. No physical print or stringing test has been performed.

WHAT WAS DONE

The background was removed with rembg. An additional color mask suppressed the neutral stand. Hunyuan3D-2 generated the actual base mesh. TRELLIS and TRELLIS.2 were also attempted but refused anonymous inference because of quota and GPU duration restrictions. The generated mesh was cleaned, oriented Z-up, and scaled to 300 mm.

The body was divided into a head, upper torso, lower torso/pelvis, two upper arms, two forearms, two hands, two thighs, two shins, and two feet. Fourteen joints were added at the neck, shoulders, elbows, wrists, waist, hips, knees, and ankles. Balls are integrated with one adjacent part; sockets are subtracted from the other. Nominal socket clearance is 0.30 mm RADIAL, meaning 0.60 mm difference in diameters. The chest required a 0.12 mm voxel repair and 0.025 mm simplification. Its shoulder split planes were moved inward 0.16 mm to eliminate tiny seam overlaps. These operations change local clearance slightly.

The parts have branching 3 mm diameter cord bores through the arms, legs and torso. The bore continues through the head to the crown. Hands and feet have 1.5 mm transverse holes intended for anchor wire. Elastic, anchor wires and hooks are not supplied. The head is solid with a through-bore, not a hollow removable-headcap design. A temporary exterior knot or washer at the crown would be needed for a first stringing experiment.

VALIDATION

Every exported STL was reopened from disk and checked. All fifteen are watertight, consistently oriented positive volumes and single connected components. Pairwise Boolean checks found no assembled-pose intersections above the 0.02 cubic mm reporting threshold. This verifies static geometry only. It does not prove articulation, adequate wall thickness, resin strength, friction, balance or successful stringing. validation.json contains the final checks. joints.json records centers and radii.

LIMITATIONS TO EXPECT

The slim silhouette and bald head are recognizable, but this is not a precise scan of the photographed doll. The face is softened, fingers are simplified or merged, and all unseen surfaces are inferred. Existing seams and hip recesses from the AI base mesh are not necessarily functional features. Feet retain the reference's high-heel arch.

Motion has not been simulated or tested. Simple spherical seats and flat parting planes can restrict bend angles, especially at the elbows and knees. There are no engineered double-joint mechanisms or swept elastic-relief slots. Thin local socket walls may need manual thickening. The small hand anchor holes and wrist transitions especially need a test print. The figure is not proven to stand unaided. Watertight does not mean mechanically print-ready.

PRINTING AND ASSEMBLY

Use millimeters. Each STL retains its assembled coordinates; a slicer's auto-arrange or center command can place parts on the plate. Print orientation, supports, resin choice, drainage and shrink compensation have not been prepared or validated. Do not print the assembled mesh as a fused object if articulation is wanted. Start with one wrist/forearm pair or one knee/thigh pair to test fit before spending material on the whole doll. Rigid brittle material can break at thin sockets or fingers. Use a material suitable for a tensioned doll and follow the manufacturer's handling guidance.

The separate parts are authoritative. assembled.glb and exploded.glb are preview scenes built from those exact final STLs. The exploded scene is a layout illustration, not a rig. assembled.png and exploded.png are Blender renders. The .blend file contains the exploded render scene.

REPRODUCING

Python dependencies include rembg, numpy, scipy, Pillow, gradio_client, trimesh, manifold3d and matplotlib. Blender 4.0.2 was used. In this sandbox, run build.sh to rebuild the engineered geometry from source_scaled.ply, repair the chest, validate and render. Run the complete build sequence, not finalize.py repeatedly, because its simplification step is not intended to be applied cumulatively. preprocess.py and generate.py document the earlier preprocessing and hosted generation attempt.
