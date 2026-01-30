import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
import threading
import os
from pathlib import Path

class YOLOv10GUI:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLOv10 Detection GUI")
        self.root.geometry("1200x800")
        
        # Initialize variables
        self.model = None
        self.model_path = "epochs_100_best.pt"
        self.current_image = None
        self.current_video = None
        self.video_playing = False
        self.cap = None
        
        # Configure style
        style = ttk.Style()
        style.theme_use('clam')
        
        self.setup_ui()
        self.load_model()
        
    def setup_ui(self):
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="YOLOv10 Object Detection", 
                                font=('Arial', 20, 'bold'))
        title_label.grid(row=0, column=0, columnspan=3, pady=10)
        
        # Control Panel (Left)
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5)
        
        # Model selection
        ttk.Label(control_frame, text="Model:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.model_label = ttk.Label(control_frame, text="epochs_100_best.pt", 
                                      foreground="green", font=('Arial', 9, 'bold'))
        self.model_label.grid(row=0, column=1, sticky=tk.W, pady=5)
        
        ttk.Button(control_frame, text="Change Model", 
                   command=self.change_model).grid(row=1, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        # Confidence threshold
        ttk.Label(control_frame, text="Confidence:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.confidence_var = tk.DoubleVar(value=0.25)
        confidence_scale = ttk.Scale(control_frame, from_=0.1, to=1.0, 
                                     variable=self.confidence_var, orient=tk.HORIZONTAL)
        confidence_scale.grid(row=2, column=1, sticky=(tk.W, tk.E), pady=5)
        self.confidence_label = ttk.Label(control_frame, text="0.25")
        self.confidence_label.grid(row=3, column=0, columnspan=2, pady=2)
        self.confidence_var.trace('w', self.update_confidence_label)
        
        # IOU threshold
        ttk.Label(control_frame, text="IOU Threshold:").grid(row=4, column=0, sticky=tk.W, pady=5)
        self.iou_var = tk.DoubleVar(value=0.45)
        iou_scale = ttk.Scale(control_frame, from_=0.1, to=1.0, 
                             variable=self.iou_var, orient=tk.HORIZONTAL)
        iou_scale.grid(row=4, column=1, sticky=(tk.W, tk.E), pady=5)
        self.iou_label = ttk.Label(control_frame, text="0.45")
        self.iou_label.grid(row=5, column=0, columnspan=2, pady=2)
        self.iou_var.trace('w', self.update_iou_label)
        
        # Buttons
        ttk.Separator(control_frame, orient=tk.HORIZONTAL).grid(row=6, column=0, columnspan=2, 
                                                                sticky=(tk.W, tk.E), pady=10)
        
        ttk.Button(control_frame, text="📷 Load Image", 
                   command=self.load_image).grid(row=7, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        ttk.Button(control_frame, text="🎥 Load Video", 
                   command=self.load_video).grid(row=8, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        ttk.Button(control_frame, text="▶️ Detect", 
                   command=self.run_detection).grid(row=9, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        self.play_button = ttk.Button(control_frame, text="▶️ Play Video", 
                                      command=self.toggle_video, state=tk.DISABLED)
        self.play_button.grid(row=10, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        ttk.Button(control_frame, text="💾 Save Result", 
                   command=self.save_result).grid(row=11, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        ttk.Button(control_frame, text="🗑️ Clear", 
                   command=self.clear_display).grid(row=12, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        # Display Panel (Center & Right)
        display_frame = ttk.Frame(main_frame)
        display_frame.grid(row=1, column=1, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Canvas for image/video display
        canvas_frame = ttk.LabelFrame(display_frame, text="Detection View", padding="5")
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self.canvas = tk.Canvas(canvas_frame, bg='gray25', width=800, height=600)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Info Panel
        info_frame = ttk.LabelFrame(display_frame, text="Detection Info", padding="10")
        info_frame.pack(fill=tk.X, pady=5)
        
        self.info_text = tk.Text(info_frame, height=8, wrap=tk.WORD, state=tk.DISABLED)
        self.info_text.pack(fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(info_frame, command=self.info_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.info_text.config(yscrollcommand=scrollbar.set)
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, 
                               relief=tk.SUNKEN, anchor=tk.W)
        status_bar.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        
    def update_confidence_label(self, *args):
        self.confidence_label.config(text=f"{self.confidence_var.get():.2f}")
        
    def update_iou_label(self, *args):
        self.iou_label.config(text=f"{self.iou_var.get():.2f}")
        
    def load_model(self):
        try:
            if os.path.exists(self.model_path):
                self.model = YOLO(self.model_path)
                self.status_var.set(f"Model loaded: {self.model_path}")
                self.model_label.config(text=os.path.basename(self.model_path), foreground="green")
            else:
                self.status_var.set("Model file not found!")
                self.model_label.config(text="No model", foreground="red")
                messagebox.showerror("Error", f"Model file not found: {self.model_path}")
        except Exception as e:
            self.status_var.set(f"Error loading model: {str(e)}")
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
            
    def change_model(self):
        file_path = filedialog.askopenfilename(
            title="Select YOLO Model",
            filetypes=[("PT files", "*.pt"), ("All files", "*.*")]
        )
        if file_path:
            self.model_path = file_path
            self.load_model()
            
    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]
        )
        if file_path:
            self.current_image = cv2.imread(file_path)
            self.current_video = None
            self.play_button.config(state=tk.DISABLED)
            self.display_image(self.current_image)
            self.status_var.set(f"Image loaded: {os.path.basename(file_path)}")
            self.update_info("Image loaded. Click 'Detect' to run detection.")
            
    def load_video(self):
        file_path = filedialog.askopenfilename(
            title="Select Video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
        )
        if file_path:
            self.current_video = file_path
            self.current_image = None
            self.video_playing = False
            self.play_button.config(state=tk.DISABLED, text="▶️ Play Video")
            
            # Show first frame
            cap = cv2.VideoCapture(file_path)
            ret, frame = cap.read()
            if ret:
                self.display_image(frame)
            cap.release()
            
            self.status_var.set(f"Video loaded: {os.path.basename(file_path)}")
            self.update_info("Video loaded. Click 'Detect' to process video.")
            
    def run_detection(self):
        if self.model is None:
            messagebox.showerror("Error", "No model loaded!")
            return
            
        if self.current_image is not None:
            self.detect_image()
        elif self.current_video is not None:
            threading.Thread(target=self.detect_video, daemon=True).start()
        else:
            messagebox.showwarning("Warning", "Please load an image or video first!")
            
    def detect_image(self):
        try:
            self.status_var.set("Running detection...")
            results = self.model(self.current_image, 
                                conf=self.confidence_var.get(),
                                iou=self.iou_var.get())
            
            # Draw results
            annotated_frame = results[0].plot()
            self.current_image = annotated_frame
            self.display_image(annotated_frame)
            
            # Update info
            detections = results[0].boxes
            info_text = f"Detections: {len(detections)}\n\n"
            
            class_counts = {}
            for box in detections:
                class_id = int(box.cls[0])
                class_name = self.model.names[class_id]
                confidence = float(box.conf[0])
                
                if class_name in class_counts:
                    class_counts[class_name] += 1
                else:
                    class_counts[class_name] = 1
                    
                info_text += f"• {class_name}: {confidence:.2f}\n"
            
            info_text += f"\n--- Summary ---\n"
            for class_name, count in class_counts.items():
                info_text += f"{class_name}: {count}\n"
                
            self.update_info(info_text)
            self.status_var.set("Detection complete!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Detection failed: {str(e)}")
            self.status_var.set("Detection failed!")
            
    def detect_video(self):
        try:
            self.status_var.set("Processing video...")
            self.play_button.config(state=tk.DISABLED)
            
            cap = cv2.VideoCapture(self.current_video)
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Create temporary video file
            output_path = "temp_output.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            frame_count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                results = self.model(frame, 
                                    conf=self.confidence_var.get(),
                                    iou=self.iou_var.get())
                annotated_frame = results[0].plot()
                out.write(annotated_frame)
                
                frame_count += 1
                if frame_count % 10 == 0:
                    self.status_var.set(f"Processing: {frame_count}/{total_frames} frames")
                
            cap.release()
            out.release()
            
            self.current_video = output_path
            self.play_button.config(state=tk.NORMAL)
            self.status_var.set("Video processing complete! Click 'Play Video' to view.")
            self.update_info(f"Video processed: {frame_count} frames\nClick 'Play Video' to view results.")
            
        except Exception as e:
            messagebox.showerror("Error", f"Video detection failed: {str(e)}")
            self.status_var.set("Video detection failed!")
            
    def toggle_video(self):
        if not self.video_playing:
            self.video_playing = True
            self.play_button.config(text="⏸️ Pause Video")
            threading.Thread(target=self.play_video, daemon=True).start()
        else:
            self.video_playing = False
            self.play_button.config(text="▶️ Play Video")
            
    def play_video(self):
        if self.current_video is None:
            return
            
        self.cap = cv2.VideoCapture(self.current_video)
        fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        delay = int(1000 / fps)
        
        while self.video_playing and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                self.video_playing = False
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop video
                continue
                
            self.display_image(frame)
            self.root.after(delay)
            
        if self.cap:
            self.cap.release()
            
    def display_image(self, image):
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to fit canvas
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            canvas_width = 800
            canvas_height = 600
            
        h, w = image_rgb.shape[:2]
        scale = min(canvas_width / w, canvas_height / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        image_resized = cv2.resize(image_rgb, (new_w, new_h))
        image_pil = Image.fromarray(image_resized)
        image_tk = ImageTk.PhotoImage(image_pil)
        
        self.canvas.delete("all")
        self.canvas.create_image(canvas_width // 2, canvas_height // 2, 
                                image=image_tk, anchor=tk.CENTER)
        self.canvas.image = image_tk  # Keep reference
        
    def update_info(self, text):
        self.info_text.config(state=tk.NORMAL)
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(1.0, text)
        self.info_text.config(state=tk.DISABLED)
        
    def save_result(self):
        if self.current_image is None and self.current_video is None:
            messagebox.showwarning("Warning", "No result to save!")
            return
            
        if self.current_image is not None:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".jpg",
                filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png"), ("All files", "*.*")]
            )
            if file_path:
                cv2.imwrite(file_path, self.current_image)
                self.status_var.set(f"Image saved: {os.path.basename(file_path)}")
                messagebox.showinfo("Success", "Image saved successfully!")
        elif self.current_video is not None:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".mp4",
                filetypes=[("MP4", "*.mp4"), ("AVI", "*.avi"), ("All files", "*.*")]
            )
            if file_path:
                import shutil
                shutil.copy(self.current_video, file_path)
                self.status_var.set(f"Video saved: {os.path.basename(file_path)}")
                messagebox.showinfo("Success", "Video saved successfully!")
                
    def clear_display(self):
        self.current_image = None
        self.current_video = None
        self.video_playing = False
        if self.cap:
            self.cap.release()
        self.canvas.delete("all")
        self.update_info("")
        self.play_button.config(state=tk.DISABLED, text="▶️ Play Video")
        self.status_var.set("Display cleared")

def main():
    root = tk.Tk()
    app = YOLOv10GUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
