const { app, BrowserWindow, dialog, ipcMain, shell } = require('electron');
const { readdir } = require('node:fs/promises');
const path = require('node:path');
const { checkSetup, processPage } = require('./engine');
const { PageQueue } = require('./queue');
const { loadQueue, saveQueue } = require('./queue-storage');
const { OpenAITranslation, selectModel, preferredDefault } = require('./openai');

const extensions = ['png', 'jpg', 'jpeg', 'webp', 'tif', 'tiff', 'avif', 'gif'];
const naturalOrder = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

function isImage(file) {
  return extensions.includes(path.extname(file).slice(1).toLowerCase());
}

async function readImages(directory) {
  const entries = await readdir(directory, { withFileTypes: true });
  entries.sort((a, b) => naturalOrder.compare(a.name, b.name));
  const images = [];
  for (const entry of entries) {
    const fullPath = path.join(directory, entry.name);
    if (entry.isDirectory()) images.push(...await readImages(fullPath));
    else if (entry.isFile() && isImage(entry.name)) images.push(fullPath);
  }
  return images;
}

let window;
let queue;
let storageError = '';
let openai;
let model;
let queueFile;

function currentState() {
  return {
    ...queue.state, storageError, model,
    models: openai.models, connected: openai.connected,
    loginPending: openai.loginPending, openaiError: openai.error
  };
}

function publish(persist = false) {
  if (persist) {
    try {
      saveQueue(queueFile, { ...queue.snapshot(), model });
      storageError = '';
    } catch (error) {
      storageError = `Could not save the queue. ${error.message}`;
    }
  }
  if (window && !window.isDestroyed()) window.webContents.send('queue:state', currentState());
}

function choose(options) {
  return dialog.showOpenDialog(window, { ...options, defaultPath: process.cwd() });
}

ipcMain.handle('queue:get', currentState);
ipcMain.handle('queue:add-files', async () => {
  const { canceled, filePaths } = await choose({
    title: 'Add manga pages',
    properties: ['openFile', 'multiSelections'],
    filters: [{ name: 'Images', extensions }]
  });
  if (canceled) return;
  const images = filePaths.filter(isImage).sort(naturalOrder.compare);
  if (!images.length) throw new Error('The selection contains no supported images.');
  queue.add(images);
});

ipcMain.handle('queue:add-folder', async () => {
  const { canceled, filePaths } = await choose({
    title: 'Add a manga folder', properties: ['openDirectory']
  });
  if (canceled) return;
  const images = await readImages(filePaths[0]);
  if (!images.length) throw new Error('This folder contains no supported images.');
  queue.add(images);
});

ipcMain.handle('queue:output', async () => {
  const { canceled, filePaths } = await choose({
    title: 'Choose output folder',
    properties: ['openDirectory', 'createDirectory']
  });
  if (!canceled) queue.setDirectory(filePaths[0]);
});

ipcMain.handle('queue:start', () => queue.start());
ipcMain.handle('queue:pause', () => queue.pause());
ipcMain.handle('queue:resume', () => queue.resume());
ipcMain.handle('queue:device', (_event, device) => queue.setDevice(device));
ipcMain.handle('openai:login', async () => {
  if (openai.loginPending) return openai.cancelLogin();
  const url = await openai.login();
  if (!url) return;
  try {
    await shell.openExternal(url);
  } catch (error) {
    await openai.cancelLogin().catch(() => {});
    throw error;
  }
});
ipcMain.handle('openai:refresh', () => openai.refresh());
ipcMain.handle('openai:model', (_event, id) => {
  if (queue.controller || !openai.models.some(entry => entry.id === id)) return;
  model = id;
  publish(true);
});
ipcMain.handle('queue:retry', () => queue.retry());
ipcMain.handle('queue:clear', () => queue.clearFinished());
ipcMain.handle('queue:clear-all', () => queue.clearAll());
ipcMain.handle('queue:remove', (_event, file) => queue.remove(file));

function createWindow() {
  window = new BrowserWindow({
    width: 960,
    height: 660,
    minWidth: 460,
    minHeight: 420,
    webPreferences: { preload: path.join(__dirname, 'preload.js'), sandbox: true }
  });
  window.loadFile(path.join(__dirname, 'index.html'));
}

app.disableHardwareAcceleration();
const primaryInstance = app.requestSingleInstanceLock();
if (!primaryInstance) app.quit();
app.whenReady().then(() => {
  if (!primaryInstance) return;
  const userData = app.getPath('userData');
  queueFile = path.join(userData, 'queue.json');
  let saved;
  try {
    saved = loadQueue(queueFile);
  } catch (error) {
    storageError = `Could not restore the saved queue. ${error.message}`;
  }
  model = saved?.model || preferredDefault;
  openai = new OpenAITranslation(path.join(userData, 'openai'));
  openai.on('change', () => {
    const selected = selectModel(openai.models, model);
    if (selected && selected.id !== model && !queue.controller) {
      model = selected.id;
      publish(true);
    } else {
      publish();
    }
  });
  queue = new PageQueue({
    checkSetup: async (signal, device) => {
      if (!openai.connected || !openai.models.some(entry => entry.id === model)) {
        throw new Error('Connect to OpenAI and choose an available translation model.');
      }
      await checkSetup(signal, device);
    },
    processPage: (file, directory, signal, stage, device, history) => processPage(
      file, directory, signal, stage, device, history,
      (lines, previous, abort) => openai.translate(model, lines, previous, abort)
    ),
    saved,
    change: (persist = true) => publish(persist)
  });
  createWindow();
  void openai.refresh().catch(() => {});
  app.on('activate', () => {
    if (!BrowserWindow.getAllWindows().length) createWindow();
  });
});
app.on('will-quit', () => openai?.close());
app.on('second-instance', () => {
  if (!window || window.isDestroyed()) createWindow();
  if (window.isMinimized()) window.restore();
  window.focus();
});
app.on('before-quit', event => {
  if (!queue?.controller) return;
  event.preventDefault();
  queue.pause();
  void queue.running.finally(() => app.quit());
});
app.on('window-all-closed', () => {
  queue?.pause();
  if (process.platform !== 'darwin') app.quit();
});
