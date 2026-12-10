const { readFileSync, renameSync, writeFileSync } = require('node:fs');

function loadQueue(file) {
  try {
    const saved = JSON.parse(readFileSync(file, 'utf8'));
    return {
      directory: typeof saved.directory === 'string' ? saved.directory : '',
      device: saved.device === 'gpu' ? 'gpu' : 'cpu',
      model: typeof saved.model === 'string' ? saved.model : undefined,
      paused: saved.paused === true,
      pages: Array.isArray(saved.pages)
        ? saved.pages.filter(page => typeof page?.file === 'string' &&
          ['Queued', 'Done', 'Failed'].includes(page.status))
        : []
    };
  } catch (error) {
    if (error.code === 'ENOENT') return {};
    throw error;
  }
}

function saveQueue(file, snapshot) {
  const temporary = `${file}.tmp`;
  writeFileSync(temporary, JSON.stringify(snapshot), 'utf8');
  renameSync(temporary, file);
}

module.exports = { loadQueue, saveQueue };
