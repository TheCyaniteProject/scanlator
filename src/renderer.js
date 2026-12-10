const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map(element => [element.id, element]));
let state;
let actionError = '';

function render(nextState) {
  state = nextState;
  const { directory, device, mode, pages, error, storageError, model,
    models, connected, loginPending, openaiError } = state;
  const done = pages.filter(page => page.status === 'Done').length;
  const failed = pages.filter(page => page.status === 'Failed').length;
  const waiting = pages.filter(page => page.status === 'Queued').length;
  const busy = mode === 'running' || mode === 'pausing';

  ui.directory.textContent = directory || 'None selected';
  ui.output.disabled = mode !== 'idle';
  ui.device.value = device;
  ui.device.disabled = busy;
  const canTranslate = connected && models.some(option => option.id === model);
  ui.connectOpenAI.disabled = busy;
  ui.connectOpenAI.textContent = loginPending ? 'Cancel sign-in'
    : connected ? 'Switch OpenAI account' : 'Connect to OpenAI';
  ui.refreshModels.disabled = busy || !connected || loginPending;
  const options = models.map(entry => new Option(entry.label, entry.id));
  ui.model.replaceChildren(...(options.length ? options : [new Option('No models available', '')]));
  ui.model.value = options.length ? model : '';
  ui.model.disabled = busy || !canTranslate;
  ui.openaiStatus.textContent = loginPending ? 'Finish signing in with your browser.'
    : connected ? (models.length ? 'OpenAI connected.' : 'OpenAI connected. No text models are available.')
      : 'Connect to OpenAI to translate pages.';
  ui.start.disabled = busy || !directory || !pages.length || !canTranslate || loginPending;
  ui.pause.textContent = mode === 'paused' ? 'Resume' : 'Pause';
  ui.pause.disabled = mode !== 'running' && (mode !== 'paused' || !canTranslate || loginPending);
  ui.retry.disabled = busy || !failed;
  ui.clear.disabled = !(done || failed);
  ui.clearAll.disabled = !pages.length;

  const summary = pages.length
    ? `${done} of ${pages.length} saved · ${failed} failed · ${waiting} queued`
    : 'Queue is empty.';
  const prefix = { running: 'Running. ', pausing: 'Pausing. ', paused: 'Paused. ' }[mode] || '';
  ui.summary.textContent = prefix + summary;
  ui.error.textContent = [...new Set([actionError, error, storageError, openaiError].filter(Boolean))].join(' ');
  ui.error.hidden = !ui.error.textContent;

  const rows = document.createDocumentFragment();
  for (const page of pages) {
    const row = document.createElement('tr');
    row.insertCell().textContent = page.file;
    row.insertCell().textContent = page.status;
    const result = row.insertCell();
    if (page.status === 'Done') {
      const count = document.createElement('div');
      count.textContent = page.found
        ? `${page.replaced} of ${page.found} text regions replaced`
        : 'No Japanese text detected';
      result.append(document.createTextNode(page.output), count);
      if (page.textOutput) {
        const textFile = document.createElement('div');
        textFile.textContent = page.textOutput;
        result.append(textFile);
      }
    } else {
      result.textContent = page.error || '';
    }
    const remove = document.createElement('button');
    remove.textContent = 'Remove';
    remove.setAttribute('aria-label', `Remove ${page.file}`);
    remove.addEventListener('click', () => runAction('remove', page.file));
    row.insertCell().append(remove);
    rows.append(row);
  }
  ui.pages.replaceChildren(rows);
}

async function runAction(action, ...args) {
  actionError = '';
  try {
    await window.scanlator[action](...args);
  } catch (error) {
    actionError = error.message.replace(/^Error invoking remote method '[^']+': Error: /, '');
  }
  if (state) render(state);
}

for (const action of ['addFiles', 'addFolder', 'output', 'start', 'retry', 'clear', 'clearAll', 'connectOpenAI', 'refreshModels']) {
  ui[action].addEventListener('click', () => runAction(action));
}
ui.pause.addEventListener('click', () => runAction(state.mode === 'paused' ? 'resume' : 'pause'));
ui.device.addEventListener('change', () => runAction('device', ui.device.value));
ui.model.addEventListener('change', () => runAction('model', ui.model.value));

window.scanlator.onState(render);
window.scanlator.get().then(initial => {
  if (!state) render(initial);
});
