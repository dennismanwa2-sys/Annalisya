# Training on your own laptop (Windows)

The cloud machine can restart in the night. Your laptop won't, as long as it's plugged in.

1. `git pull` in the project, so this folder is up to date.
2. **Speed test first:** double-click `speed_test.bat`. It installs the simulator (first time only),
   then trains for 2 minutes and prints a line like
   `This computer: 1500 steps/s ... One 8-hour night = 43 million steps`.
   The cloud does about 1770 steps/s, so you can compare.
3. **Overnight:** double-click `train_overnight.bat` (8 hours), or run `train_overnight.bat 6` for 6 hours.
   - It keeps the laptop awake while it runs (no settings to change), and lets it sleep again after.
   - It uses every CPU core but one, so the laptop stays usable but the fans will run.
   - If anything crashes it waits 10 s and continues from the last save (saved every ~1.5 min).
   - Close the window to stop; run it again later and it continues where it left off.
   - The brain is saved in `runs\spider8_laptop\brain.pt`. If `hardware\spider\spider8_brain.pt`
     exists (the cloud-trained brain), the first run starts from it instead of from scratch.

Keep it plugged in, lid open, on a desk (not a bed or blanket, so air can get to the fan).
Training can't harm the laptop: if it gets hot it just slows itself down.
