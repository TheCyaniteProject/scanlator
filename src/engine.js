const { execFile } = require('node:child_process');
const { existsSync } = require('node:fs');
const { mkdtemp, open, rm, unlink } = require('node:fs/promises');
const path = require('node:path');
const { tmpdir } = require('node:os');
const sharp = require('sharp');

const windows = process.platform === 'win32';
const virtualPython = path.join(__dirname, '..', '.venv', ...(windows
  ? ['Scripts', 'python.exe'] : ['bin', 'python']));
const python = process.env.SCANLATOR_PYTHON || (existsSync(virtualPython)
  ? virtualPython : windows ? 'python' : 'python3');

function run(command, args, { input, signal, device = 'cpu' } = {}) {
  return new Promise((resolve, reject) => {
    const child = execFile(command, args, {
      signal, windowsHide: true, maxBuffer: 16 * 1024 * 1024,
      env: { ...process.env, PYTHONUTF8: '1', OMP_THREAD_LIMIT: '2', SCANLATOR_DEVICE: device }
    }, (error, stdout, stderr) => {
      if (!error) return resolve(stdout);
      if (error.code === 'ENOENT') {
        return reject(new Error(`Could not find ${command}. See the setup instructions in README.md.`));
      }
      reject(new Error(stderr.trim() || error.message));
    });
    child.stdin.on('error', () => {});
    child.stdin.end(input);
  });
}

function manga(args, options) {
  return run(python, [path.join(__dirname, 'manga.py'), ...args], options);
}

async function checkSetup(signal, device) {
  return manga(['--check'], { signal, device });
}

function escapeMarkup(text) {
  return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

async function renderPage(cleaned, labels, signal) {
  const { width } = await sharp(cleaned).metadata();
  const maximumFont = Math.max(12, Math.round(width * 0.025));
  const overlays = [];
  for (const { box, english, outlined } of labels) {
    signal.throwIfAborted();
    const [left, top, right, bottom] = box;
    const w = right - left;
    const h = bottom - top;
    const text = escapeMarkup(english.replace(/\s+/g, ' ').trim());
    const makeLabel = (size, color, wrap) => sharp({
      text: {
        text: `<span foreground="${color}" insert_hyphens="false">${text}</span>`,
        font: `Sans Bold ${size}`, width: w - 4, align: 'centre', rgba: true, wrap
      }
    }).png().toBuffer({ resolveWithObject: true });

    let high = Math.min(maximumFont, Math.max(5, Math.floor(h * 0.65)));
    let low = 3;
    let font = 3;
    let wrap = 'word';
    let label;
    while (low <= high) {
      const size = Math.floor((low + high) / 2);
      const candidate = await makeLabel(size, 'black', wrap);
      if (candidate.info.height <= h - 4 && candidate.info.width <= w - 4) {
        font = size;
        label = candidate;
        low = size + 1;
      } else {
        high = size - 1;
      }
    }
    if (!label) {
      wrap = 'word-char';
      label = await makeLabel(font, 'black', wrap);
    }
    const fit = async image => {
      if (image.info.width <= w - 4 && image.info.height <= h - 4) return image;
      return sharp(image.data).resize(w - 4, h - 4, { fit: 'inside' })
        .png().toBuffer({ resolveWithObject: true });
    };
    label = await fit(label);
    const x = left + Math.floor((w - label.info.width) / 2);
    const y = top + Math.floor((h - label.info.height) / 2);
    if (outlined) {
      const white = await fit(await makeLabel(font, 'white', wrap));
      for (const [dx, dy] of [[-1,0], [1,0], [0,-1], [0,1], [-1,-1], [-1,1], [1,-1], [1,1]]) {
        overlays.push({ input: white.data, left: x + dx, top: y + dy });
      }
    }
    overlays.push({ input: label.data, left: x, top: y });
  }
  return sharp(cleaned).composite(overlays).png().toBuffer();
}

async function savePage(directory, input, image, japanese, signal) {
  const base = path.parse(input).name;
  for (let i = 1; ; i++) {
    signal.throwIfAborted();
    const suffix = i === 1 ? '' : `-${i}`;
    const output = path.join(directory, `${base}-en${suffix}.png`);
    const textOutput = path.join(directory, `${base}${suffix}.txt`);
    const entries = [[output, image], [textOutput, japanese]];
    const opened = [];
    try {
      for (const [destination, data] of entries) {
        const file = await open(destination, 'wx');
        opened.push({ destination, data, file });
      }
      for (const { file, data } of opened) {
        await file.writeFile(data);
        await file.close();
      }
      return { output, textOutput };
    } catch (error) {
      for (const { file, destination } of opened) {
        await file.close().catch(() => {});
        await unlink(destination).catch(() => {});
      }
      if (error.code === 'EEXIST' && opened.length < entries.length) continue;
      throw error;
    }
  }
}

async function processPage(file, directory, signal, stage, device, history = [], translate) {
  stage('Reading');
  const image = await sharp(file).autoOrient().flatten({ background: '#fff' }).png().toBuffer();
  signal.throwIfAborted();

  const temporary = await mkdtemp(path.join(tmpdir(), 'scanlator-'));
  try {
    const cleaned = path.join(temporary, 'cleaned.png');
    const regions = path.join(temporary, 'regions.npz');
    const japaneseLines = JSON.parse(await manga(['--read', regions], { input: image, signal, device }));
    signal.throwIfAborted();
    let dialogue = [];
    let labels = [];
    if (japaneseLines.length) {
      stage('Translating');
      const english = await translate(japaneseLines, history, signal);
      signal.throwIfAborted();
      dialogue = japaneseLines.map((ja, index) => ({ ja, en: english[index] }));
      stage('Drawing');
      labels = JSON.parse(await manga(['--draw', regions, cleaned], { input: JSON.stringify(english), signal }));
    }
    const result = labels.length ? await renderPage(cleaned, labels, signal) : image;
    const japanese = dialogue.map(line => line.ja).join('\n\n');
    stage('Saving files');
    const saved = await savePage(directory, file, result, japanese ? japanese + '\n' : '', signal);
    return { ...saved, found: japaneseLines.length, replaced: labels.length, dialogue };
  } finally {
    await rm(temporary, { recursive: true, force: true });
  }
}

module.exports = { checkSetup, processPage };

if (require.main === module) {
  const device = process.argv.includes('--gpu') ? 'gpu' : 'cpu';
  const command = process.argv[2] === '--install'
    ? manga(['--install'], { device }) : checkSetup(undefined, device);
  command.then(result => console.log(result.trim())).catch(error => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
