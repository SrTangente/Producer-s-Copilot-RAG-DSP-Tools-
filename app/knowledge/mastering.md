# Mastering for streaming

## Targeting -14 LUFS integrated
tags: mastering, loudness, -14 lufs, lufs, integrated loudness, streaming, target
The target for this tool is -14 LUFS integrated, the level streaming services use as a reference, within about half a loudness unit either way. Measure the whole track, not a single loud section. Louder is not better: if a service turns the track down, any extra limiting only costs dynamics. Ambient music is mastered quieter, around -16 LUFS, to keep its calm and space.

## Keeping the true peak below -1 dBTP
tags: mastering, true peak, -1 dbtp, ceiling, limiter, inter-sample, lossy
Set the limiter ceiling to -1 dBTP so that the file does not clip once it is converted to MP3 or AAC. Measure the true peak, not the sample peak, since inter-sample peaks can go above the ceiling after decoding. If the true peak is too high, lower the ceiling or the input gain of the limiter by a few tenths of a dB. Use oversampling in the limiter if it offers it.

## A simple mastering chain
tags: mastering, chain, eq, compression, limiter, order, master bus, glue
A light chain is enough: a gentle broad EQ of 1-2 dB, optional glue compression of 1-2 dB on the peaks, saturation if the track needs warmth, and a limiter at the end. Fix problems in the mix first and do not use the master to rescue a weak balance. Compare to a reference at the same loudness after each change, since any louder version sounds better.

## Limiter settings and how much gain reduction
tags: mastering, limiter, gain reduction, attack, release, transparent, pumping
Raise the input of the limiter until the integrated loudness reaches the target, and watch the gain reduction: 2-4 dB is transparent, 6 dB or more starts to pump and flatten the drums. A longer release is smoother, a short one is louder but can distort bass. If it takes more than 4-5 dB to get to -14 LUFS, return to the mix and reduce the peaks of the kick and snare so the limiter has less to do.

## Checking the final master
tags: mastering, checklist, final check, mono compatibility, loudness, peak, headroom
Before export check four things: integrated loudness near the target, true peak below -1 dBTP, a mono fold-down that keeps the bass and kick, and a quick listen on headphones and a phone. Export at 44.1 kHz and 16 bit with dither, and keep a lossless copy. Listen to the start and end for clicks, and for fades that cut the last note too early.
