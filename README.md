# homr-web

homr-web is [homr](https://github.com/liebharc/homr) 1.0.0, the optical music recognition program by Christian
Liebhardt and the homr contributors, ported to TypeScript so it can read printed music in a web browser. It uses
opencv.js 5.0.0 and onnxruntime-web 1.31.1 (WebAssembly, one thread), with homr's own full-size models.

Every step was checked against homr itself: on 19 test pages, the port gives the same notes as homr.

It is the music reader in PageToKeys, which runs it on the device and sends nothing anywhere. See https://pagetokeys.com/ or https://pagetokeys.app/

## Credits

- Uses homr (https://github.com/liebharc/homr), licensed under AGPL-3.0.
- homr model weights by the homr contributors, https://github.com/liebharc/homr, licensed under CC BY-SA 4.0.
- opencv.js (@techstark/opencv-js 5.0.0), Apache-2.0.
- onnxruntime-web 1.31.1 by Microsoft, MIT.

## Licence

homr-web is a changed version of the code in homr's `homr/` folder, so it keeps homr's licence: the GNU Affero
General Public License version 3 (LICENSE) with the homr app permission (LICENSE_EXCEPTION.md). In this repository
the permission covers `src/`, the port of homr's `homr/` folder. Everything else here (`scripts/`, `check/`, `py/`)
is AGPL-3.0 only.

| File | What it is |
|---|---|
| LICENSE | GNU AGPL-3.0, the text published at https://www.gnu.org/licenses/agpl-3.0.txt |
| LICENSE_EXCEPTION.md | homr's app permission, word for word from homr 1.0.0 |
| LICENSE_WEIGHTS.md | homr's terms for its model weights (CC BY-SA 4.0), word for word from homr 1.0.0 |
| LICENSE_FAQ.md | homr's licence FAQ, word for word from homr 1.0.0 (LICENSE_WEIGHTS.md refers to it) |
| licences/CC-BY-SA-4.0.txt | Creative Commons Attribution-ShareAlike 4.0 International, the full legal code |
| licences/opencv-js-LICENSE.txt | opencv.js's licence (Apache-2.0) |
| licences/onnxruntime-LICENSE.txt | onnxruntime-web's licence (MIT) |

The model weights aren't in this repository: the pack takes them from your own homr install. They are used unchanged
(no fine-tuning, no fp16 versions) and stay plain ONNX files, never encrypted or locked. The pack puts the licence
texts beside every set of files it makes.

## What changed from homr

- homr's Python is rewritten in TypeScript (`src/`), step for step, with homr's file and function named at the top of
  each file. OpenCV and NumPy calls become opencv.js and plain arrays; `src/warpAffine.ts` reproduces OpenCV's own
  `warpAffine` arithmetic so the staff images match homr's exactly.
- The title (RapidOCR in homr) is left out: homr-web reads the music only.
- It runs as a web worker (`src/worker.ts`) and reports its progress symbol by symbol.

## Packing it for a web app

```
npm install
npm run pack -- --out <folder> [--models <the homr folder in site-packages>]
```

Without --models, set HOMR to the homr program in its Python virtual environment (run `homr --init` there first).
The pack writes `<folder>/1.0.0/`: manifest.json, the files cut into gzip parts of at most 2 MB (.part files), and the licences.
It refuses any file whose checksum isn't the expected one (never homr's fp16 models).

`npm run typecheck` checks the source.

## Using it

src/worker.ts runs as a classic worker. Send `{ type: 'init', files }` with each file's parts, then
`{ type: 'read', id, image: { width, height, channels, data } }`. It answers `loading`, `ready`, `progress`,
`result { id, musicXml, seconds }` and `error { id?, message, kind }`.

## Checking it against homr

`py/` holds the Python scripts that dump homr's own results for one page, step by step (they import homr 1.0.0).
`check/` holds the scripts that compare each step of the port with those dumps, for example:

```
python -I py/dump1.py <page.png> <dump dir>
HOMR_MODELS=<the homr folder in site-packages> npx tsx check/step1.ts <dump dir>
```

Each script says at its top what it checks and how to run it.

## The build PageToKeys uses

PageToKeys' music reader 1.0.0 runs `homr-worker.js` with SHA-256
`35278d8176711ee2bbe46eeaba1a07964353fcd8a5d7683a1a9d070afc94a596`, built from this source by `npm run pack` (homr-web
0.1.1, the package-lock.json here).

## Contact

- Bugs: open an issue at https://github.com/AceProgrammer/homr-web/issues
- Questions and ideas: start a discussion at https://github.com/AceProgrammer/homr-web/discussions
- Other enquiries: leoncwilliams [at] gmail [dot] com
