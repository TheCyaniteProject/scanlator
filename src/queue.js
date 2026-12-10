const { stat } = require('node:fs/promises');

class PageQueue {
  constructor({ checkSetup, processPage, change, saved = {} }) {
    Object.assign(this, { checkSetup, processPage, change });
    this.state = {
      mode: 'idle', directory: saved.directory || '',
      device: saved.device === 'gpu' ? 'gpu' : 'cpu', error: '', pages: []
    };
    this.paths = new Set();
    for (const page of saved.pages || []) {
      if (this.paths.has(page.file)) continue;
      this.paths.add(page.file);
      this.state.pages.push(page);
    }
    if (saved.paused && this.state.pages.some(page => page.status === 'Queued')) {
      this.state.mode = 'paused';
    }
    this.verified = false;
  }

  snapshot() {
    const { directory, device, mode, pages } = this.state;
    return {
      directory,
      device,
      paused: mode !== 'idle',
      pages: pages.map(page => ['Done', 'Failed'].includes(page.status)
        ? page : { file: page.file, status: 'Queued' })
    };
  }

  add(paths) {
    for (const file of paths) {
      if (this.paths.has(file)) continue;
      this.paths.add(file);
      this.state.pages.push({ file, status: 'Queued' });
    }
    this.change();
  }

  setDirectory(directory) {
    if (this.state.mode !== 'idle') return;
    Object.assign(this.state, { directory, error: '' });
    this.change();
  }

  setDevice(device) {
    if (this.controller || !['cpu', 'gpu'].includes(device) || this.state.device === device) return;
    Object.assign(this.state, { device, error: '' });
    this.verified = false;
    this.change();
  }

  start() {
    const { mode, pages } = this.state;
    this.begin(mode === 'paused' || !pages.some(page => page.status === 'Queued'));
  }

  resume() {
    if (this.state.mode === 'paused') this.begin(false);
  }

  begin(rerun) {
    const { state } = this;
    if (this.controller || !state.directory || !state.pages.length) return;
    const controller = new AbortController();
    this.controller = controller;
    state.error = '';
    state.mode = 'running';
    this.change();
    this.running = this.drain(controller.signal, rerun);
  }

  pause() {
    if (this.state.mode !== 'running') return;
    this.state.mode = 'pausing';
    this.controller.abort();
    this.change();
  }

  async drain(signal, rerun) {
    const { state } = this;
    try {
      if (!(await stat(state.directory)).isDirectory()) throw new Error('Choose an output folder.');
      if (!this.verified) {
        await this.checkSetup(signal, state.device);
        this.verified = true;
      }
      if (signal.aborted) return;
      if (rerun) {
        state.pages = state.pages.map(({ file }) => ({ file, status: 'Queued' }));
        this.change();
      }
      while (!signal.aborted) {
        const page = state.pages.find(item => item.status === 'Queued');
        if (!page) break;
        const controller = new AbortController();
        const pageSignal = AbortSignal.any([signal, controller.signal]);
        const history = state.pages.slice(0, state.pages.indexOf(page))
          .filter(item => item.status === 'Done' && Array.isArray(item.dialogue) && item.dialogue.length)
          .slice(-3).map(item => item.dialogue);
        this.active = { page, controller };
        try {
          const result = await this.processPage(page.file, state.directory, pageSignal, stage => {
            page.status = stage;
            this.change(false);
          }, state.device, history);
          Object.assign(page, { ...result, status: 'Done' });
        } catch (error) {
          if (signal.aborted) {
            page.status = 'Queued';
          } else {
            Object.assign(page, { status: 'Failed', error: error.message });
          }
        } finally {
          this.active = null;
        }
        this.change();
      }
    } catch (error) {
      if (!signal.aborted) state.error = error.message;
    } finally {
      this.controller = null;
      state.mode = signal.aborted && state.pages.some(page => page.status === 'Queued') ? 'paused' : 'idle';
      this.change();
    }
  }

  remove(file) {
    if (!this.paths.delete(file)) return;
    this.state.pages = this.state.pages.filter(page => page.file !== file);
    if (this.active?.page.file === file) this.active.controller.abort();
    if (this.state.mode === 'paused' && !this.state.pages.some(page => page.status === 'Queued')) {
      this.state.mode = 'idle';
    }
    this.change();
  }

  retry() {
    for (const page of this.state.pages) {
      if (page.status === 'Failed') {
        page.status = 'Queued';
        delete page.error;
      }
    }
    this.change();
  }

  clearFinished() {
    this.state.pages = this.state.pages.filter(page => {
      if (page.status !== 'Done' && page.status !== 'Failed') return true;
      this.paths.delete(page.file);
      return false;
    });
    this.change();
  }

  clearAll() {
    this.state.pages = [];
    this.paths.clear();
    this.state.error = '';
    if (this.controller) {
      this.state.mode = 'pausing';
      this.controller.abort();
    } else {
      this.state.mode = 'idle';
    }
    this.change();
  }
}

module.exports = { PageQueue };
