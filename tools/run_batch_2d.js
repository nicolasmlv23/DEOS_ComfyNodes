// Paste in the browser console of the 2D machine's ComfyUI tab (workflow DEOS_Concept_x4 loaded).
// Runs test_01..test_05 one after another with FIXED seeds (same 5 characters for any workflow variant).
// Result: window.__batch = [{id, seconds, ok}], and files output/DEOS/test_0N_{front,back,left}.png
(async () => {
  const N = id => app.graph.getNodeById(id);
  const W = (n, name) => n.widgets.find(w => w.name === name);
  const set = (id, name, v) => { const w = W(N(id), name); w.value = v; w.callback && w.callback(v); };
  const ids = [1, 2, 3, 4, 5].map(i => 'test_0' + i);
  window.__batch = [];
  for (let i = 0; i < ids.length; i++) {
    set(1, 'character_id', ids[i]);                  // node 1: DEOSCharacterId
    W(N(2), 'control_after_generate').value = 'fixed'; set(2, 'seed', 101 + i);   // keywords (the character)
    W(N(40), 'control_after_generate').value = 'fixed'; set(40, 'seed', 201 + i); // candidate seeds
    const t0 = performance.now();
    const r = await app.queuePrompt(0, 1);
    const pid = r && r.prompt_id || (await (await fetch('/api/queue')).json()).queue_running[0]?.[1];
    let ok = null;
    while (ok === null) {
      await new Promise(r => setTimeout(r, 2000));
      const h = await (await fetch('/api/history/' + pid)).json();
      if (h[pid]) ok = h[pid].status.status_str === 'success';
    }
    window.__batch.push({ id: ids[i], seconds: Math.round((performance.now() - t0) / 1000), ok });
    console.log(window.__batch.at(-1));
  }
})();
