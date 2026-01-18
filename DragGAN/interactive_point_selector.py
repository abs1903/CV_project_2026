#!/usr/bin/env python3
"""
Interactive tool to select drag points on images.
Click to select start points (red) and target points (blue).
"""

import os
import sys
import argparse
import numpy as np
import PIL.Image
import PIL.ImageDraw
import PIL.ImageTk
import tkinter as tk
from tkinter import messagebox

class PointSelector:
    def __init__(self, image_path, output_points_file=None):
        self.image_path = image_path
        self.output_points_file = output_points_file
        self.image = PIL.Image.open(image_path)
        
        # Scale image if too large for display
        max_display_size = 800
        if max(self.image.size) > max_display_size:
            scale = max_display_size / max(self.image.size)
            new_size = (int(self.image.size[0] * scale), int(self.image.size[1] * scale))
            self.display_image = self.image.resize(new_size, PIL.Image.Resampling.LANCZOS)
            self.scale_factor = scale
        else:
            self.display_image = self.image.copy()
            self.scale_factor = 1.0
        
        self.points = []  # List of (start_point, target_point) tuples
        self.current_pair = None  # (start_point, None) when selecting target
        self.point_radius = 8
        self.line_width = 3
        
        # Setup GUI
        self.root = tk.Tk()
        self.root.title(f"Point Selector - {os.path.basename(image_path)}")
        
        # Image canvas
        self.canvas = tk.Canvas(
            self.root, 
            width=self.display_image.size[0], 
            height=self.display_image.size[1],
            cursor="crosshair"
        )
        self.canvas.pack()
        
        # Bind mouse click
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Motion>", self.on_motion)
        
        # Instructions
        self.instruction_label = tk.Label(
            self.root,
            text="Instructions:\n1. Click to place START point (red)\n2. Click to place TARGET point (blue)\n3. Repeat for more point pairs\n4. Press 'Done' when finished",
            justify=tk.LEFT,
            padx=10,
            pady=5
        )
        self.instruction_label.pack()
        
        # Buttons
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=10)
        
        self.done_button = tk.Button(
            button_frame,
            text="Done",
            command=self.on_done,
            bg="#4CAF50",
            fg="white",
            font=("Arial", 12, "bold"),
            padx=20,
            pady=5
        )
        self.done_button.pack(side=tk.LEFT, padx=5)
        
        self.clear_button = tk.Button(
            button_frame,
            text="Clear Last Pair",
            command=self.clear_last_pair,
            bg="#f44336",
            fg="white",
            padx=10,
            pady=5
        )
        self.clear_button.pack(side=tk.LEFT, padx=5)
        
        self.reset_button = tk.Button(
            button_frame,
            text="Reset All",
            command=self.reset_all,
            bg="#ff9800",
            fg="white",
            padx=10,
            pady=5
        )
        self.reset_button.pack(side=tk.LEFT, padx=5)
        
        # Status label
        self.status_label = tk.Label(
            self.root,
            text=f"Ready. Select start point for pair {len(self.points) + 1}...",
            fg="blue",
            font=("Arial", 10)
        )
        self.status_label.pack(pady=5)
        
        # Display image
        self.tk_image = PIL.ImageTk.PhotoImage(self.display_image)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)
        
        self.hover_circle = None
        
    def image_to_original_coords(self, x, y):
        """Convert display coordinates to original image coordinates."""
        if self.scale_factor == 1.0:
            return int(y), int(x)  # PIL uses (row, col) = (y, x)
        else:
            orig_x = x / self.scale_factor
            orig_y = y / self.scale_factor
            return int(orig_y), int(orig_x)  # PIL uses (row, col) = (y, x)
    
    def original_to_display_coords(self, y, x):
        """Convert original image coordinates to display coordinates."""
        if self.scale_factor == 1.0:
            return int(x), int(y)
        else:
            return int(x * self.scale_factor), int(y * self.scale_factor)
    
    def on_click(self, event):
        """Handle mouse click."""
        x, y = event.x, event.y
        
        # Convert to original image coordinates (row, col) = (y, x)
        orig_y, orig_x = self.image_to_original_coords(x, y)
        
        if self.current_pair is None:
            # Starting a new pair - select start point
            self.current_pair = ([orig_y, orig_x], None)
            self.status_label.config(text=f"Pair {len(self.points) + 1}: Start point selected. Click for target point...")
        else:
            # Complete the pair - select target point
            start_point = self.current_pair[0]
            target_point = [orig_y, orig_x]
            self.points.append((start_point.copy(), target_point))
            self.current_pair = None
            self.status_label.config(text=f"Pair {len(self.points)} completed! Select start point for pair {len(self.points) + 1}...")
        
        self.redraw()
    
    def on_motion(self, event):
        """Handle mouse motion to show hover effect."""
        x, y = event.x, event.y
        
        # Remove previous hover circle
        if self.hover_circle:
            self.canvas.delete(self.hover_circle)
        
        # Show hover circle if selecting target point
        if self.current_pair is not None:
            r = self.point_radius
            self.hover_circle = self.canvas.create_oval(
                x - r, y - r, x + r, y + r,
                outline="blue", width=2, dash=(2, 2)
            )
    
    def clear_last_pair(self):
        """Clear the last point pair."""
        if self.points:
            self.points.pop()
            self.status_label.config(text=f"Last pair cleared. Select start point for pair {len(self.points) + 1}...")
            self.redraw()
        elif self.current_pair is not None:
            self.current_pair = None
            self.status_label.config(text="Ready. Select start point for pair 1...")
            self.redraw()
    
    def reset_all(self):
        """Reset all points."""
        self.points = []
        self.current_pair = None
        self.status_label.config(text="Reset. Select start point for pair 1...")
        self.redraw()
    
    def redraw(self):
        """Redraw the canvas with all points and arrows."""
        # Reload base image
        self.canvas.delete("all")
        self.tk_image = PIL.ImageTk.PhotoImage(self.display_image)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)
        
        # Draw all completed pairs
        for start_point, target_point in self.points:
            self.draw_pair(start_point, target_point)
        
        # Draw current incomplete pair if exists
        if self.current_pair is not None:
            start_point = self.current_pair[0]
            disp_x, disp_y = self.original_to_display_coords(start_point[0], start_point[1])
            r = self.point_radius
            self.canvas.create_oval(
                disp_x - r, disp_y - r, disp_x + r, disp_y + r,
                fill="red", outline="darkred", width=2
            )
    
    def draw_pair(self, start_point, target_point):
        """Draw a point pair with arrow."""
        # Convert to display coordinates
        sx, sy = self.original_to_display_coords(start_point[0], start_point[1])
        tx, ty = self.original_to_display_coords(target_point[0], target_point[1])
        
        r = self.point_radius
        
        # Draw arrow line
        self.canvas.create_line(sx, sy, tx, ty, fill="white", width=self.line_width)
        
        # Draw arrowhead (simplified)
        dx = tx - sx
        dy = ty - sy
        length = np.sqrt(dx**2 + dy**2)
        if length > 0:
            arrowhead_size = 12
            dx_norm = dx / length
            dy_norm = dy / length
            # Arrowhead points
            arrow_base_x = tx - arrowhead_size * dx_norm
            arrow_base_y = ty - arrowhead_size * dy_norm
            perp_x = -dy_norm * arrowhead_size * 0.5
            perp_y = dx_norm * arrowhead_size * 0.5
            
            self.canvas.create_polygon(
                tx, ty,
                arrow_base_x + perp_x, arrow_base_y + perp_y,
                arrow_base_x - perp_x, arrow_base_y - perp_y,
                fill="white", outline="white"
            )
        
        # Draw start point (red)
        self.canvas.create_oval(
            sx - r, sy - r, sx + r, sy + r,
            fill="red", outline="darkred", width=2
        )
        
        # Draw target point (blue)
        self.canvas.create_oval(
            tx - r, ty - r, tx + r, ty + r,
            fill="blue", outline="darkblue", width=2
        )
    
    def on_done(self):
        """Save points and close."""
        if not self.points:
            messagebox.showwarning("Warning", "No points selected! Please select at least one point pair.")
            return
        
        # Format output
        points_list = [pair[0] for pair in self.points]
        targets_list = [pair[1] for pair in self.points]
        
        print("\n" + "="*60)
        print("Selected Points:")
        print("="*60)
        print(f"Points (start): {points_list}")
        print(f"Targets (end): {targets_list}")
        print("="*60)
        print("\nYou can use these in your script:")
        print(f"--points \"{';'.join([f'{p[0]},{p[1]}' for p in points_list])}\"")
        print(f"--targets \"{';'.join([f'{t[0]},{t[1]}' for t in targets_list])}\"")
        
        # Save to file if requested
        if self.output_points_file:
            with open(self.output_points_file, 'w') as f:
                f.write(f"# Points selected for {os.path.basename(self.image_path)}\n")
                f.write(f"# Format: points and targets in [y, x] format\n\n")
                f.write(f"points = {points_list}\n")
                f.write(f"targets = {targets_list}\n")
            print(f"\nPoints saved to: {self.output_points_file}")
        
        self.root.quit()
    
    def run(self):
        """Start the GUI event loop."""
        self.root.mainloop()
        return self.points


def main():
    parser = argparse.ArgumentParser(description='Interactive point selector for DragGAN')
    parser.add_argument('image', type=str, help='Path to image file')
    parser.add_argument('--output', '-o', type=str, help='Output file to save points (optional)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        sys.exit(1)
    
    selector = PointSelector(args.image, args.output)
    selector.run()


if __name__ == "__main__":
    main()
