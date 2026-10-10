"""A kit for trying the camera side on your own phone video and your own photos.

Nothing here runs in the shop. It helps you prepare and measure:

* products.json        the products you test with, each with a fixed ID
* video checks         is this phone video usable, and a still frame from it
* the zone tool        draw racks, trolley and lines on that frame; it writes the camera settings
* photo folders        your photos, sorted into the folders `enroll` and `eval-recognition` read
* the truth file       what really happened in a test video, written in a spreadsheet
* detector training    checks for a labelled dataset, and the Colab notebook that trains the model

Nothing here claims an accuracy. The numbers come from `shelfledger-vision eval-*` on what you
give it.
"""
