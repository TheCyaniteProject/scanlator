const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('scanlator', {
  get: () => ipcRenderer.invoke('queue:get'),
  addFiles: () => ipcRenderer.invoke('queue:add-files'),
  addFolder: () => ipcRenderer.invoke('queue:add-folder'),
  output: () => ipcRenderer.invoke('queue:output'),
  start: () => ipcRenderer.invoke('queue:start'),
  pause: () => ipcRenderer.invoke('queue:pause'),
  resume: () => ipcRenderer.invoke('queue:resume'),
  device: value => ipcRenderer.invoke('queue:device', value),
  connectOpenAI: () => ipcRenderer.invoke('openai:login'),
  refreshModels: () => ipcRenderer.invoke('openai:refresh'),
  model: value => ipcRenderer.invoke('openai:model', value),
  retry: () => ipcRenderer.invoke('queue:retry'),
  clear: () => ipcRenderer.invoke('queue:clear'),
  clearAll: () => ipcRenderer.invoke('queue:clear-all'),
  remove: file => ipcRenderer.invoke('queue:remove', file),
  onState: callback => ipcRenderer.on('queue:state', (_event, state) => callback(state))
});
