from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.image import Image
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.clock import Clock
from kivy.graphics.texture import Texture
from kivy.uix.gridlayout import GridLayout
from kivy.core.window import Window
from kivy.utils import get_color_from_hex
from kivy.graphics import Color, Rectangle
from kivy.uix.anchorlayout import AnchorLayout
from kivy.lang import Builder
import cv2
import numpy as np
import tensorflow as tf
import os
import joblib

Builder.load_string('''
<ModernButton@Button>:
    background_color: 0, 0, 0, 0
    background_normal: ''
    canvas.before:
        Color:
            rgba: (0.2, 0.6, 0.8, 1) if self.state == 'normal' else (0.1, 0.5, 0.7, 1)
        RoundedRectangle:
            pos: self.pos
            size: self.size
            radius: [10,]
    font_size: '16sp'
    bold: True
    padding: [15, 15]
    
<ResetButton@Button>:
    background_color: 0, 0, 0, 0
    background_normal: ''
    canvas.before:
        Color:
            rgba: (0.9, 0.3, 0.3, 1) if self.state == 'normal' else (0.8, 0.2, 0.2, 1)
        RoundedRectangle:
            pos: self.pos
            size: self.size
            radius: [10,]
    font_size: '16sp'
    bold: True
    padding: [15, 15]
    
<ResultLabel@Label>:
    canvas.before:
        Color:
            rgba: 0.15, 0.15, 0.15, 1
        RoundedRectangle:
            pos: self.pos
            size: self.size
            radius: [10,]
    padding: [10, 10]
    font_size: '16sp'
    halign: 'center'
    valign: 'middle'
    text_size: self.size
''')

MODEL_PATH2 = "logistic_reeegression_model.pkl"

model2 = joblib.load(MODEL_PATH2)

class EggGenderApp(App):
    def build(self):
        Window.clearcolor = get_color_from_hex('#F0F0F0')
        Window.size = (600, 700)
        self.title = 'Egg Gender Detector'
        
        self.is_detecting = True
        self.last_frame = None
        
        main_layout = BoxLayout(orientation='vertical', padding=20, spacing=15)
        
        title_box = BoxLayout(size_hint_y=None, height=50)
        title_label = Label(
            text='EGG GENDER DETECTOR', 
            font_size='22sp', 
            bold=True,
            color=get_color_from_hex('#2C3E50')
        )
        title_box.add_widget(title_label)
        main_layout.add_widget(title_box)
        
        camera_container = BoxLayout(padding=5)
        with camera_container.canvas.before:
            Color(0.9, 0.9, 0.9, 1)
            self.camera_rect = Rectangle(pos=camera_container.pos, size=camera_container.size)
        camera_container.bind(pos=self.update_rect, size=self.update_rect)
        
        self.image = Image()
        camera_container.add_widget(self.image)
        main_layout.add_widget(camera_container)
        
        button_container = BoxLayout(
            size_hint_y=None,
            height=80,
            spacing=20,
            padding=[40, 10]
        )
        
        self.capture_button = Builder.load_string('''
ModernButton:
    text: 'CAPTURE 📷'
    size_hint_x: 1
''')
        self.capture_button.bind(on_press=self.capture_image)
        button_container.add_widget(self.capture_button)
        
        self.reset_button = Builder.load_string('''
ResetButton:
    text: 'RESET ↻'
    size_hint_x: 1
    disabled: True
''')
        self.reset_button.bind(on_press=self.reset_detection)
        button_container.add_widget(self.reset_button)
        
        main_layout.add_widget(button_container)
        
        results_box = BoxLayout(orientation='vertical', size_hint_y=None, height=120, spacing=10)
        
        result_title = Label(
            text='DETECTION RESULTS', 
            size_hint_y=None, 
            height=30,
            color=get_color_from_hex('#2C3E50'),
            font_size='16sp',
            bold=True
        )
        results_box.add_widget(result_title)
        
        result_container = BoxLayout(size_hint_y=None, height=80)
        self.result_text = Builder.load_string('''
ResultLabel:
    text: 'Ready to detect egg gender'
''')
        result_container.add_widget(self.result_text)
        results_box.add_widget(result_container)
        
        main_layout.add_widget(results_box)
        
        self.capture = cv2.VideoCapture(0)  # You might need to change this to 0 depending on your setup
        Clock.schedule_interval(self.update, 1.0 / 30.0)
        return main_layout
    
    def update_rect(self, instance, value):
        self.camera_rect.pos = instance.pos
        self.camera_rect.size = instance.size
    
    def update(self, dt):
        if self.is_detecting:
            ret, frame = self.capture.read()
            if ret:
                self.last_frame = frame.copy()
                frame = cv2.copyMakeBorder(frame, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(60, 76, 92))
                
                frame = cv2.flip(frame, 0)
                buffer = frame.tobytes()
                texture = Texture.create(size=(frame.shape[1], frame.shape[0]), colorfmt='bgr')
                texture.blit_buffer(buffer, colorfmt='bgr', bufferfmt='ubyte')
                self.image.texture = texture
    def fit_ellipse(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 50, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) > 0:
            largest_contour = max(contours, key=cv2.contourArea)
            if len(largest_contour) >= 5:
                ellipse = cv2.fitEllipse(largest_contour)
                cv2.ellipse(image, ellipse, (0, 255, 0), 2)
                long_axis = max(ellipse[1])
                short_axis = min(ellipse[1])
                shape_index = (short_axis / long_axis)
                return image, long_axis, short_axis, shape_index
        return image, None, None, None

    def remove_background(self, image):
        mask = np.zeros(image.shape[:2], np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        rect = (10, 10, image.shape[1] - 10, image.shape[0] - 10)
        cv2.grabCut(image, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        return image * mask2[:, :, np.newaxis]
    def capture_image(self, instance):
        if not self.is_detecting:
            return
            
        if self.last_frame is None:
            self.result_text.text = "Error: No camera frame available"
            return
            
        try:
            # Temporarily stop the live preview
            self.is_detecting = False
            
            # Process the last captured frame
            processed_image, gender, confidence,pred = self.process_image(self.last_frame.copy())
            self.display_result(processed_image, gender, confidence,pred)
            
            # Enable reset button and disable capture button
            self.reset_button.disabled = False
            self.capture_button.disabled = True
            
        except Exception as e:
            self.result_text.text = f"Error: {str(e)}"
            print(f"Error in processing image: {e}")
            self.is_detecting = True  # Re-enable live preview on error
    
    def reset_detection(self, instance):
        # Re-enable live camera preview
        self.is_detecting = True
        
        # Reset UI elements
        self.result_text.text = "Ready to detect egg gender"
        self.reset_button.disabled = True
        self.capture_button.disabled = False
    
    def process_image(self, frame):
        try:
            # Crop to square
            height, width, _ = frame.shape
            min_dim = min(height, width)
            
            start_x = (width - min_dim) // 2
            start_y = (height - min_dim) // 2
            end_x = start_x + min_dim
            end_y = start_y + min_dim
            
            cropped_frame = frame[start_y:end_y, start_x:end_x]
            back = self.remove_background(cropped_frame)
            image1,long_axis,short_axis,shape_index = self.fit_ellipse(back)
            # Draw the crop region on the original frame for display
            cv2.rectangle(frame, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)
            
            # Process the image for prediction
            rgb_image = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2RGB)
            resized_image = cv2.resize(rgb_image, (224, 224))
            normalized_image = resized_image.astype('float32') / 255.0
            input_image = np.expand_dims(normalized_image, axis=0)
            print(short_axis)
            print(long_axis)
            print(shape_index)
            predictions = model2.predict([[short_axis,long_axis,shape_index]])
            print(predictions[0])
            confidence = float(predictions[0]) if predictions[0] > 0.5 else float(1 - predictions[0])
            gender = "Male" if predictions[0] > 0.5 else "Female"
            text_position = (start_x + 10, start_y + 30)
            cv2.putText(frame, f"{gender}: {confidence*100:.1f}%", 
                        text_position, cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (46, 204, 113), 2)
            
            return back, gender, confidence * 100,predictions
        
        except Exception as e:
            print(f"Error in processing image: {e}")
            return frame, "Error", 0
    
    def display_result(self, image, gender, confidence,pred):
        try:
            buffer = cv2.flip(image, 0).tobytes()
            texture = Texture.create(size=(image.shape[1], image.shape[0]), colorfmt='bgr')
            texture.blit_buffer(buffer, colorfmt='bgr', bufferfmt='ubyte')
            self.image.texture = texture
            
            if gender == "Male":
                gender_text = "[b][color=#3498DB]MALE[/color][/b]"
            elif gender == "Female":
                gender_text = "[b][color=#E74C3C]FEMALE[/color][/b]"
            else:
                gender_text = f"[b][color=#F39C12]{gender}[/color][/b]"
            result_text = f'Gender :{gender_text} •   Confidence: [b]{confidence:.1f}%[/b] Prediction :{pred}'
            self.result_text.text = result_text
            self.result_text.markup = True
        
        except Exception as e:
            self.result_text.text = f"Display error: {str(e)}"
            print(f"Error in displaying results: {e}")

if __name__ == '__main__':
    import os
    os.environ['KIVY_GL_BACKEND'] = 'sdl2'
    EggGenderApp().run()