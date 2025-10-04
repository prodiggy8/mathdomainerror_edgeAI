import tensorflow as tf
from uuid import uuid4
from pathlib import Path
import numpy as np
from glob import glob
from PIL import Image
from datetime import datetime
import os
from pymongo import MongoClient
from typing import Optional, List, Dict

MONGO_URI: str = "mongodb://localhost:27017/", 
DB_NAME: str = "inference_db"

class Classifier:
    def __init__(self):
        self.corn_model_path = Path('resources/corn_model.tflite')
        self.corn_model_path = Path('resources/wheat_model.tflite')
        self.canopy_model_path = Path('resources/canopy_model.h5')

        self.drone_dir = Path('datasets/drone_images')
        self.drone_output = Path('datasets/drone_output')
        self.drone_output.mkdir(parents=True, exist_ok=True)  # Create output directory
        
        
        self.canopy = tf.keras.models.load_model(self.model_path)
        self.corn = tf.lite.Interpreter(model_path=self.model_path)
        self.corn.allocate_tensors()

        # Setup MongoDB connection
        self.mongo_client = MongoClient(MONGO_URI)
        self.db = self.mongo_client[DB_NAME]
        self.collection = self.db['inferences']
        self.collection.create_index("image_id")
        self.collection.create_index("timestamp")

        self.datetime = datetime.now()
        
    def canopy(self, size = (512, 512)) -> List[Dict]:
        """
        Process all drone images, generate masks, and store results in MongoDB.
        
        Args:
            size: Tuple of (width, height) for output mask size
            
        Returns:
            List of result dictionaries
        """
        results = []
        im_files = sorted([f for f in glob(os.path.join(self.drone_dir, "*")) if f.lower().endswith((".png",".jpg",".jpeg"))])
        
        for img_path in im_files:
            img_id = str(uuid4())
            name = os.path.basename(img_path)

            
            # Load and preprocess image
            im = Image.open(img_path).convert('RGB').resize(size, Image.BILINEAR)
            im_array = np.asarray(im, np.float32) / 255.0
            im_batch = np.expand_dims(im_array, axis=0)
            
            pred = self.model.predict(im_batch, verbose=0)
            p = pred[0]  # Shape: (224, 224, 1) or (224, 224)
            m = (p > 0.5).astype(np.uint8)
            cover = 100.0 * m.mean()
            
            mask_resized = Image.fromarray((m * 255).squeeze(), mode='L').resize(size, Image.NEAREST)
            
            # Save mask image
            mask_filename = f"{name}_mask.png"
            mask_path = self.drone_output / mask_filename
            mask_resized.save(mask_path)
            
            # Create result dictionary
            res = {
                "image_id": img_id,
                "original_image": name,
                "original_path": str(img_path),
                "mask_image": mask_filename,
                "mask_path": str(mask_path),
                "cover_percentage": round(float(cover), 2),
                "n_altercations_disease": self.corn(im_array),
                "timestamp": self.datetime,
                "image_size": {
                    "width": size[0],
                    "height": size[1]
                },
                "processed": True
            }
            
            # Store in MongoDB
            try:
                insert_result = self.collection.insert_one(res)
                res['mongo_id'] = str(insert_result.inserted_id)
            except Exception as e:
                res['mongo_id'] = None
                res['error'] = str(e)
            
            results.append(res)
        
        return results
    
    def corn(self, input_data: List[float]) -> int:
        """
        Make a prediction using the corn model.
        
        Args:
            input_data: List of 10 float features
            
        Returns:
            Dictionary with prediction results
        """
        if len(input_data) != 10:
            raise ValueError("Input data must have exactly 10 features.")
        
        input_data = np.array(input_data, dtype=np.float32).reshape(1, 10)
        
        input_details = self.corn.get_input_details()
        output_details = self.corn.get_output_details()
        
        self.corn.set_tensor(input_details[0]['index'], input_data)
        self.corn.invoke()
        
        prediction = self.corn.get_tensor(output_details[0]['index'])
        prediction_value = float(prediction[0][0])
        
        predicted_class = 1 if prediction_value > 0.5 else 0
        
        return predicted_class