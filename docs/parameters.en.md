# Numbers used in the simulation and where they come from (2026-12-26)

[中文](参数来源.md) ・ [日本語](parameters.ja.md) ・ English

| What | Value | Source |
|---|---|---|
| Joint range (flexion/extension, degrees) | shoulder 88/144, elbow 34/145, carpus 20/170, hip 54/143, stifle 46/146, hock 35/163 | measured on 20 adult sheep with a goniometer, PubMed 22535465 |
| Gait | cycle 0.60 s, 60 % of it on the ground, stride 0.695 m, speed 1.13 m/s | Biomechanical gait analysis in sheep 2024, PMC11144912 |
| Behaviour in the 3 hours before birth (medians, 64 births) | 41 contractions (7.9 % of the time, in 98 % of ewes); hind legs stretched 15 times (98 %); getting up or lying down 16.5 times; circling 7.5 times (92 %); head raised 12 times (81 %); pawing 10 times (75 %); lying 44 % of the time; parts of the lamb visible in 78 % | Gebhard 2026, PMC13786109 |
| When it changes | most behaviours clearly increase only in the last hour and are strongest in the last 30 minutes; feeding decreases | same |
| What a difficult birth looks like | parts of the lamb are visible for much longer than in a normal birth (p < 0.001) | same |
| Definition of a difficult birth | not born 30 minutes after pushing began | same (citing Anderson 2014) |
| Water bag visible until birth | mean 25.4 minutes, median 18.6, range 2.6–86.5 (60 ewes) | Sheep Peripartum Behavior Score 2026, PMC13857645 |
| Start of licking | median 14.5 seconds; the first licking bout lasts a median of 51 minutes | same |
| Second stage until the first lamb | mean 39.5 minutes; mean gap between twins 55 minutes; 92 % give birth lying down; 64 % between 18:00 and 06:00 | PMC13169182 (lying and night shares are its figures for the Akkaraman breed) |
| Contractions of the uterus | about 40 per hour, 30–40 mmHg each | Fitzpatrick & Dobson 1979 (quoted from a ScienceDirect overview page) |
| Causes of difficult births (302 hospital cases) | cervix not fully open 40 %, twisted uterus 20 %, wrong position 15 %, lamb too large 14 % | PMC9297778 (hospital cases, not typical of ordinary farms) |
| Size of the lamb | birth weight 4.85±1.12 kg, head girth 25.3±1.6 cm, chest girth 36.7±3.9 cm | 434 young Dohne Merino ewes |
| Lamb getting up | first attempt after about 5 minutes; a vigorous lamb suckles within 30 minutes | East Friesian study from Argentina; Australian Sheep CRC |

No source found, chosen by the author: the ewe's pelvic inlet (first 10.5 cm high × 8.5 cm wide, later 12.1 × 9.6 cm, ±8 % between animals, see below), elasticity of the soft birth canal, force of the abdominal muscles, share of weight of the body parts.

## Which numbers were measured and which were fitted
- **With a source**: shoulder width of the lamb 7.04 cm (Dohne) / 8.19 cm (Dorper), chest girth 36.76 / 36.02 cm, head girth 25.26 / 25.03 cm (CUT thesis).
- **No measurement found, fitted to the outcome**: inner size of the pelvis 9.6×12.1 cm, abdominal pressure 110 mmHg, speed at which the birth canal opens, how far the chest can be compressed. They were adjusted until the median time from the water bag to birth in normal births agreed with the 18.6 minutes of the paper (24 simulated births, 21 born, median about 18.7 minutes). "The duration of normal births agrees" is therefore not an independent check.
- **Known deviations**: breech, both front legs back, and hind legs first are easier to deliver in the simulation than in reality.
- **Crowding**: 1.1–1.8 square metres per ewe, 12–30 per pen; mostly sheep, and all births take place lying on the side (92 % give birth lying down in the paper).
- **Time lying**: 41–47 % in the simulation, 44 % in the paper for the 3 hours before birth.

## Limp lambs, larger pens, several cameras (added 12-26)
| What | Value | Source |
|---|---|---|
| Looseness of the lamb's joints, distribution of weight, friction on the ground | see `src/limp.py` | **chosen by the author**, no data from papers; judged only by whether it looks like a newborn lamb |
| Height at which the lamb appears when the ewe lies on her side | about 20 cm above the ground for sheep, about 21.5 cm for goats | measured from the position of the pelvis in the animal models |
| Dung, bits of straw, colour of the mucus, amount of blood | different for every lamb | **chosen by the author**; in a real photograph (Commons 078) newborn lambs are whitish pink with blood, so the range goes from whitish pink to yellow-brown |
| Pen | 8–15 × 6–10 metres, 1.1–1.8 square metres per animal, 25–85 animals | made larger and more crowded, like real pens; the area is close to common recommendations |
| Cameras | roof looking down / both long walls / four corners, all recorded at the same time | to compare which is best; the tests decide |
