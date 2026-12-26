// Reads a table of any size here, in the person's browser, and keeps what the app can work with.
// A CSV is streamed once: every row is counted, and an even random sample is kept (reservoir sampling), so an 800 MB file never has to travel.
const ROWS = 300000, BYTES = 45e6, enc = new TextEncoder()
const say = m => postMessage(m), gz = async parts => new Uint8Array(await new Response(new Blob(parts).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer())
async function csv(file) {
  const rd = file.stream().getReader(); let keep = [], K = 0, n = 0, head = null, carry = [], inQ = false, prev = 10, sep = 0, len = 0, done = 0, told = 0, w = 0, next = 0
  const jump = () => { w *= Math.exp(Math.log(Math.random()) / K); next += Math.floor(Math.log(Math.random()) / Math.log(1 - w)) + 1 }
  const cut = (c, a, b) => { if (!carry.length) return c.slice(a, b); const all = [...carry, c.subarray(a, b)], o = new Uint8Array(all.reduce((s, x) => s + x.length, 0)); let q = 0; for (const x of all) { o.set(x, q); q += x.length } return o }
  const row = (c, a, b) => {
    if (len <= 1 && (len === 0 || prev === 13)) { carry = []; return }                                     // an empty line
    if (!head) head = cut(c, a, b)
    else { if (n < K) keep.push([n, cut(c, a, b)]); else { if (n === K) { w = Math.exp(Math.log(Math.random()) / K); next = K + Math.floor(Math.log(Math.random()) / Math.log(1 - w)) } if (n === next) { keep[Math.floor(Math.random() * K)] = [n, cut(c, a, b)]; jump() } } n++ }
    carry = []
  }
  for (;;) {
    const { value: c, done: end } = await rd.read(); if (end) break
    if (!K) {
      if ((c[0] === 0xff && c[1] === 0xfe) || (c[0] === 0xfe && c[1] === 0xff)) throw new Error(`${file.name} is saved as UTF-16. Save it as "CSV UTF-8" and try again.`)
      let lines = 0; for (let i = 0; i < c.length; i++) if (c[i] === 10) lines++; K = Math.max(1000, Math.min(ROWS, Math.floor(BYTES / (c.length / Math.max(lines, 1)))))
      const f = { 44: 0, 59: 0, 9: 0, 124: 0 }; for (let i = 0; i < c.length && c[i] !== 10; i++) if (c[i] in f) f[c[i]]++; sep = +Object.keys(f).sort((a, b) => f[b] - f[a])[0]
    }
    let a = 0
    for (let i = 0; i < c.length; i++) {
      const b = c[i]
      if (inQ) { if (b === 34) inQ = false; else if (b === 10 && len > 1e6) { inQ = false; row(c, a, i); a = i + 1; len = 0; prev = b; continue } }   // a quote that never closes must not swallow the file
      else if (b === 10) { row(c, a, i); a = i + 1; len = 0; prev = b; continue }
      else if (b === 34 && (len === 0 || prev === sep || prev === 34)) inQ = true
      prev = b; len++
    }
    if (a < c.length) carry.push(c.slice(a)); done += c.length; const now = performance.now(); if (now - told > 90) { told = now; say({ p: done / file.size, rows: n, name: file.name }) }
  }
  if (carry.length) row(new Uint8Array(0), 0, 0)
  if (!head) throw new Error(`${file.name} is empty.`)
  keep.sort((x, y) => x[0] - y[0]); const nl = enc.encode('\n'), parts = [head, nl]; for (const [, r] of keep) parts.push(r, nl)
  say({ p: 1, rows: n, name: file.name, packing: true }); return { body: await gz(parts), total: n, gz: true }
}
const LIMIT = { xlsx: 15, xls: 15, parquet: 100, pdf: 30, docx: 30, txt: 10, md: 10 }
onmessage = async e => {
  try {
    const out = []
    for (const f of e.data) {
      const kind = f.name.split('.').pop().toLowerCase(); let r
      if (kind === 'csv' || kind === 'tsv') r = await csv(f)
      else if (!(kind in LIMIT)) throw new Error(`I cannot read ${f.name}. I take CSV, Excel, Parquet, PDF, Word and text files.`)
      else if (f.size > LIMIT[kind] * 1e6) throw new Error(`${f.name} is over the ${LIMIT[kind]} MB limit for this kind of file. ${/xls|parquet/.test(kind) ? 'Save it as CSV: those can be any size.' : ''}`)
      else r = { body: new Uint8Array(await f.arrayBuffer()), total: 0, gz: false }
      out.push({ name: f.name, size: f.size, ...r })
    }
    const head = enc.encode(JSON.stringify(out.map(o => ({ name: o.name, size: o.size, total: o.total, gz: o.gz, len: o.body.length })))), all = new Uint8Array(4 + head.length + out.reduce((s, o) => s + o.body.length, 0))
    if (all.length > 130e6) throw new Error('Together these files are too big. Add them one at a time.')
    new DataView(all.buffer).setUint32(0, head.length); all.set(head, 4); let q = 4 + head.length; for (const o of out) { all.set(o.body, q); q += o.body.length }
    postMessage({ all }, [all.buffer])
  } catch (x) { say({ error: x?.message || 'That file could not be read.' }) }
}
