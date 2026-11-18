@echo off
call "%~dp0.venv\Scripts\activate.bat"
set SHELFLEDGER_ITEM_TRACKER=ownlong

set SHELFLEDGER_ITEM_MEMORY_S=0.3
@echo off
setlocal
rem Live camera, the detector itself names each packet (no Gemini). YOLO26 finds the packets, the basket and people (on the graphics card), and says
rem each packet. A window opens with the names and the cart with prices. Press q in it to stop.
rem Nothing is sent anywhere (dry run). Needs the internet for Gemini; without it packets stay
rem unnamed and nothing is billed wrongly.
rem Needs: detector-yolo26-seg.onnx  detector-yolo26-seg-names-options.txt  gallery-gemini.json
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
for %%F in (detector-yolo26-seg.onnx detector-yolo26-seg-names-options.txt products.json prices.json camera-config.json .env) do (
  if not exist %%F (
    echo Cannot find %%F in this folder.
    exit /b 1
  )
)
set /p OPT=<detector-yolo26-seg-names-options.txt
set SRC=%1
echo %1| findstr /b /i "http rtsp" >nul && goto havesrc
echo %1| findstr /r "^[0-9]$" >nul && set SRC=camera:%1
:havesrc
set GPU=--gpu
if /i "%2"=="cpu" set GPU=
if exist trace-live rmdir /s /q trace-live
echo Watching %SRC%. Put a packet in the basket. Press q in the window to stop.
python -m shelfledger.vision.cli run --config camera-config.json --source %SRC% %OPT% --products products.json --prices prices.json --auto-trolley 1 --naming-frames 5 --min-sharpness 40 %GPU% --show --server http://127.0.0.1:8000 --key camera.key --trace-dir trace-live --max-fps 20 --warmup-s 3

