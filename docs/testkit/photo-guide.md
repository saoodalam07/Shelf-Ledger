# Photo guide: pictures of your products

The camera side recognises a product by comparing it with photos you took of it. Better photos
give better recognition, and a result is only believable if the photos you test with are
different from the photos you enrolled with.

## 1. Take the photos (iPhone)

* Settings → Camera → Formats → **Most Compatible**. This saves JPEG instead of HEIC. HEIC
  photos are skipped (and reported) by the kit.
* 3 to 5 products to start. Pick products that look different from each other. Two flavours of
  the same brand look almost the same to the built-in colour comparison, so do not expect it to
  tell them apart.
* For each product take **at least 30 photos**, in three different sets (see step 3):
  * **enroll** set: about 20 photos
  * **calibrate** set: about 10 to 20 photos
  * **test** set: about 10 to 20 photos
* Vary things between photos: distance, angle, hand holding it, on the shelf, in the trolley,
  light from a window and from the shop lamps. The test set should look like the real video.
* Do not take 20 almost identical photos in a row. They count as one photo for learning.

## 2. Put them in folders named after the product

```
photos-enroll/
    Dairy Milk/       IMG_0001.jpg ...
    Lays Classic/     ...
photos-calibrate/
    Dairy Milk/ ...
photos-test/
    Dairy Milk/ ...
```

Add the products once (this gives each one a fixed ID in `products.json`):

```
shelfledger-testkit products add "Dairy Milk" "Lays Classic" "Pepsi 500ml"
shelfledger-testkit products list
```

The folder name must match the product name (capital letters do not matter).

## 3. Sort them into the folders the camera side reads

```
shelfledger-testkit organize-photos --from photos-enroll    --out sorted/enroll
shelfledger-testkit organize-photos --from photos-calibrate --out sorted/calibrate
shelfledger-testkit organize-photos --from photos-test      --out sorted/test
```

It prints what it copied and what it **skipped**: duplicates, HEIC files, unreadable files, a
folder with no matching product, a product with fewer than 10 photos. If anything was skipped the
command exits with 1, so you notice. Fix it and run again.

## 4. Check that the sets do not share a photo

```
shelfledger-testkit check-overlap sorted/enroll sorted/test
shelfledger-testkit check-overlap sorted/calibrate sorted/test
shelfledger-testkit check-overlap sorted/enroll sorted/calibrate
```

If a photo is in two sets the score would look better than the truth. Remove it from one set.

## 5. Enroll, calibrate, measure

```
shelfledger-vision enroll           --photos sorted/enroll --out gallery.json
shelfledger-vision calibrate        --gallery gallery.json --photos sorted/calibrate --out calibrator.json
shelfledger-vision eval-recognition --gallery gallery.json --calibrator calibrator.json --photos sorted/test
```

(`enroll` also writes a `.sha256` file next to the gallery; the other commands read it
automatically.)

Read the result honestly:

* The numbers describe **these photos of these products only**. They say nothing about other
  products or other shops.
* The number to watch is how many were **wrong but automatic** (billed to the wrong product
  without anyone checking). Keep it at 0. Wrong guesses that go to "review needed" are fine.
* With few photos a perfect score does not prove much. Take more test photos before you trust it.
