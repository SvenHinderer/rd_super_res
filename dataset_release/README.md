# 60 GHz Chirp-Sequence Radar Dataset for Range-Doppler Super-Resolution in Pedestrian Environments

## Abstract

This dataset contains 39,312 frames of raw, real-valued baseband data recorded with a hand-held
Infineon BGT60TR13C 60 GHz chirp-sequence radar in 27 indoor and outdoor pedestrian locations in
Stuttgart, Germany. The data cover scenes from empty walkways and passages to dense crowds, including
streets, subway stations, university buildings, a parking lot, and a wine festival. It is intended for
research on range-Doppler processing, super-resolution, pedestrian motion analysis, and radar sensing
under realistic hand-held movement.

The dataset comprises 4,914 recordings, each containing eight consecutive frames. Every frame consists
of 64 chirps with 512 fast-time samples. The radar was mostly carried at walking speed; a few
recordings were collected at low bicycle speed. No camera images or object annotations were recorded.

The data were collected in September 2025 for the paper

> S. Hinderer, J. Riese, Z. Yin, B. Yang, "Super-Resolution of Range-Doppler Maps: A Case Study with
> Chirp-Sequence Radar and Transformer", [arXiv:2608.27354](https://arxiv.org/abs/2608.27354), 2026.

The code of the paper, including the creation of the training data from this dataset, is available
at https://github.com/SvenHinderer/rd_super_res.

**Keywords:** 60 GHz radar; chirp-sequence radar; FMCW radar; millimeter-wave radar;
range-Doppler maps; baseband data; pedestrian environments; super-resolution; machine learning

## Content

The release contains NumPy recordings, one radar configuration file and one range-Doppler video per
location, as well as `README.md` and `example.py`. A separate ZIP archive is provided for each location.
After download, extract the archives and use `README.md` and `example.py` as described below.

```
<location>/
    <location>_<year>_<month>_<day>_<hour>_<minute>_<second>.npy    one recording
    metadata/
        config.txt        configuration of the radar
        <location>.mp4    video of the range-Doppler maps of all recordings
example.py                loads a recording and computes its range-Doppler maps
```

A recording is a NumPy array of type float32 and shape (8, 64, 512): 8 consecutive frames with
64 chirps per frame and 512 fast-time samples per chirp. The values are the real-valued baseband
signal (in-phase component only) of one receive antenna. No images were recorded.

The frames of a recording are 100 ms apart. Between two recordings there is a pause of about 1.2 s
to reduce the correlation between the recordings. The file name contains the start time of the recording.

| Location | Environment | Recordings | Frames | Date | Split in the paper |
|---|---|---|---|---|---|
| `bibliothek_universitaet` | indoor | 285 | 2280 | 2025-09-29 | train |
| `gehweg_eberhardtstrasse` | outdoor | 58 | 464 | 2025-09-02 | train |
| `gehweg_sued` | outdoor | 185 | 1480 | 2025-09-02 | train |
| `klett_passage` | indoor | 172 | 1376 | 2025-09-27 | test |
| `klett_passage_2` | indoor | 130 | 1040 | 2025-09-27 | train |
| `koenigsbau_passagen` | indoor | 330 | 2640 | 2025-09-27 | train |
| `koenigstrasse_1` | outdoor | 142 | 1136 | 2025-09-02 | -- |
| `koenigstrasse_2` | outdoor | 137 | 1096 | 2025-09-02 | train |
| `koenigstrasse_3` | outdoor | 136 | 1088 | 2025-09-02 | train |
| `koenigstrasse_4` | outdoor | 353 | 2824 | 2025-09-13 | val |
| `koenigstrasse_5` | outdoor | 352 | 2816 | 2025-09-13 | train |
| `koenigstrasse_6` | outdoor | 225 | 1800 | 2025-09-27 | train |
| `marienstrasse` | outdoor | 122 | 976 | 2025-09-30 | test |
| `parkplatz_pwr9` | outdoor | 166 | 1328 | 2025-09-29 | train |
| `personentunnel_hbf` | indoor | 123 | 984 | 2025-09-13 | train |
| `personentunnel_hbf_2` | indoor | 118 | 944 | 2025-09-13 | val |
| `pwr47` | indoor | 490 | 3920 | 2025-09-26 | train |
| `pwr9` | indoor | 263 | 2104 | 2025-09-29 | test |
| `s_bahn_station_hbf` | indoor | 128 | 1024 | 2025-09-27 | -- |
| `s_bahn_station_stadtmitte` | indoor | 159 | 1272 | 2025-09-30 | val |
| `s_bahn_station_uni` | indoor | 234 | 1872 | 2025-09-26 | train |
| `tuebinger_strasse` | outdoor | 1 | 8 | 2025-09-30 | -- |
| `tuebinger_strasse_2` | outdoor | 152 | 1216 | 2025-09-30 | test |
| `tuebinger_strasse_3` | outdoor | 145 | 1160 | 2025-09-30 | train |
| `u_bahn_station_rotebuehlplatz` | indoor | 93 | 744 | 2025-09-30 | val |
| `weindorf_1` | outdoor | 102 | 816 | 2025-09-02 | test |
| `weindorf_2` | outdoor | 113 | 904 | 2025-09-02 | train |

The scenes range from empty places to dense crowds (subway stations, a wine festival). The radar
was carried at walking speed. A few recordings were taken at low speed on a bicycle.

## Training, validation and test split

The split of the paper is done by location: all recordings of a location belong to the same set.
Three of the five test locations (`klett_passage`, `tuebinger_strasse_2`,
`weindorf_1`) are other zones of sites that also occur in the training set and were recorded on the same day.
Two of the four validation locations (`koenigstrasse_4`, `personentunnel_hbf_2`) are other zones of training sites.

| Set | Locations | Recordings | Frames |
|---|---|---|---|
| Training | `bibliothek_universitaet`, `gehweg_eberhardtstrasse`, `gehweg_sued`, `klett_passage_2`, `koenigsbau_passagen`, `koenigstrasse_2`, `koenigstrasse_3`, `koenigstrasse_5`, `koenigstrasse_6`, `parkplatz_pwr9`, `personentunnel_hbf`, `pwr47`, `s_bahn_station_uni`, `tuebinger_strasse_3`, `weindorf_2` | 3109 | 24872 |
| Validation | `koenigstrasse_4`, `personentunnel_hbf_2`, `s_bahn_station_stadtmitte`, `u_bahn_station_rotebuehlplatz` | 723 | 5784 |
| Test | `klett_passage`, `marienstrasse`, `pwr9`, `tuebinger_strasse_2`, `weindorf_1` | 811 | 6488 |
| Not used | `koenigstrasse_1`, `s_bahn_station_hbf`, `tuebinger_strasse` | 271 | 2168 |

## Radar configuration

| Parameter | Value |
|---|---|
| Sensor | Infineon BGT60TR13C, 1 transmit and 1 receive antenna |
| Frequency sweep | 59 GHz to 63 GHz (bandwidth 4 GHz, center frequency 61 GHz) |
| Samples per chirp | 512 at 2.56 MHz (chirp duration 200 us) |
| Chirp repetition time | 220 us |
| Chirps per frame | 64 (coherent processing interval 14.08 ms) |
| Frame repetition time | 100 ms |
| IF gain, high-pass, low-pass | 33 dB, 80 kHz, 1.28 MHz |
| Range resolution, maximum range | 3.747 cm (c / 2B), 9.59 m |
| Velocity resolution, maximum velocity | 0.1745 m/s, 5.58 m/s |

The complete configuration is stored in `metadata/config.txt` of each location.

## Range-Doppler maps and low-resolution data

`example.py` (NumPy and Matplotlib only) shows the processing that is used in the paper:

1. The mean of each chirp is removed.
2. The fast-time samples and the chirps are weighted with Hamming windows.
3. Range FFT of the real-valued signal (only non-negative frequencies) and Doppler FFT.
4. The range bin at zero frequency (DC) is dropped, which gives 256 x 64 range-Doppler bins (range bins
   1 to 256, 3.75 cm to 9.59 m). The first five range bins (up to 19 cm) contain the coupling between
   the transmit and receive antennas; in the paper they are excluded from all losses and metrics.

Low-resolution data (half the range and velocity resolution) is derived by **truncation**: only the
center 256 fast-time samples (half the bandwidth) of the center 32 chirps (half the coherent processing
interval) are kept, and the mean of each chirp is removed over these 256 samples, as a radar with the
smaller bandwidth would. Maximum range and velocity are unchanged.

```bash
python example.py                                   # first recording of the dataset
python example.py weindorf_1/<recording>.npy
```

## Videos

The videos show the range-Doppler maps (power in dB, the same color scale for all videos) of all
frames of a location in recording order, at 10 frames per second, without the pauses between recordings.

## Citation and license

If you use this dataset, please cite the paper and the dataset:

```bibtex
@article{hinderer2026superresolution,
  title   = {Super-Resolution of Range-{D}oppler Maps: A Case Study with Chirp-Sequence Radar and Transformer},
  author  = {Hinderer, Sven and Riese, Jonathan and Yin, Zheming and Yang, Bin},
  journal = {arXiv preprint arXiv:2608.27354},
  year    = {2026}
}

@misc{hinderer2026dataset,
  title     = {60 {GHz} Chirp-Sequence Radar Dataset for Range-{D}oppler Super-Resolution in Pedestrian Environments},
  author    = {Hinderer, Sven and Riese, Jonathan and Yin, Zheming and Yang, Bin},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.25162236}
}
```

The dataset is licensed under the Creative Commons Attribution 4.0 International license
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
