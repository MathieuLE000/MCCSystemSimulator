# PM2D  
run twocells.py  
run visualize.py  
run ffmpeg -framerate 10 -pattern_type glob -i "frames_viz/*.png" -pix_fmt yuv420p two_cells_simulation.mp4  