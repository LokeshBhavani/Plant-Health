@echo off
cd /d C:\Users\LOKESH\Desktop\4-1
call env\Scripts\activate.bat
python webcam_detector.py --model general_plant_model.tflite --labels general_plant_model_labels.json --calibration general_plant_model_calibration.json --camera 1
pause