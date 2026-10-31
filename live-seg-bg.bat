@echo off
setlocal
rem BACKGROUND NAMING (experiment): the picture never waits for Gemini. Same as live-seg.bat otherwise.
rem Live camera: YOLO26 finds packets, the basket and people (on the graphics card), Gemini names
rem each packet. A window opens with the names and the cart with prices. Press q in it to stop.
rem Nothing is sent anywhere (dry run). Needs the internet for Gemini; without it packets stay
rem unnamed and nothing is billed wrongly.
rem Needs: detector-yolo26-seg.onnx  detector-yolo26-seg-options.txt  gallery-gemini.json
rem        calibrator-gemini.json  products.json  prices.json  camera-config.json  .env
rem Use:  .\live-yolo.bat http://192.168.100.179:4747/video     (a phone address)
rem       .\live-yolo.bat 0                                      (a camera number)
rem       .\live-yolo.bat test-fast1.mp4                         (a video)
rem Add  cpu  as the second word to run on the processor instead of the graphics card.
cd /d "%~dp0"
if "%1"=="" (
    echo Give the camera: .\live-yolo.bat http://192.168.100.179:4747/video
    exit /b 1
)
for %%F in (detector-yolo26-seg.onnx detector-yolo26-seg-options.txt gallery-gemini.json calibrator-gemini.json products.json prices.json camera-config.json .env) do (
  if not exist %%F (
    echo Cannot find %%F in this folder.
    exit /b 1
  )
)
set /p OPT=<detector-yolo26-seg-options.txt
set SRC=%1
echo %1| findstr /b /i "http rtsp" >nul && goto havesrc
echo %1| findstr /r "^[0-9]$" >nul && set SRC=camera:%1
:havesrc
set GPU=--gpu
if /i "%2"=="cpu" set GPU=
if exist trace-live rmdir /s /q trace-live
echo Watching %SRC%. Put a packet in the basket. Press q in the window to stop.
python -m shelfledger.vision.cli run --config camera-config.json --source %SRC% %OPT% --gemini --gallery gallery-gemini.json --calibrator calibrator-gemini.json --products products.json --prices prices.json --auto-trolley 1 --naming-frames 5 --min-sharpness 40 --background-naming 3 %GPU% --show --dry-run --out live-events.jsonl --trace-dir trace-live --max-fps 20 --warmup-s 0.5
