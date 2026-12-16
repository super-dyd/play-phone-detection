/* infer.js —— 浏览器端推理核心
 * 职责：加载 phone.onnx / pose.onnx，做 letterbox 预处理与后处理，
 * 产出「原图坐标」下的手机框与人体关键点。
 * 依赖：onnxruntime-web（index.html 中以全局 ort 引入）。
 */
const Infer = (() => {
  const DETECT_IMGSZ = 512; // 手机检测输入尺寸（与训练一致）
  const POSE_IMGSZ = 640;   // 姿态输入尺寸
  const DET_CONF = 0.1;     // 检测原始门槛（压低，交给上层做空间分档）
  const POSE_CONF = 0.35;   // 姿态置信度门槛（配合 NMS 去重，平衡"完整"与"不重复"）
  const NMS_IOU = 0.45;     // 检测 NMS 的 IoU 阈值
  const POSE_NMS_IOU = 0.5; // 姿态 NMS 的 IoU 阈值
  const MAX_PERSONS = 5;    // 最多保留的人体数
  // 若诊断显示框坐标都落在 0~1（归一化），把这里改成 true
  const BOX_NORM = false;

  let detSession = null;
  let poseSession = null;

  // 复用的离屏画布，用于 letterbox 缩放
  const off = document.createElement('canvas');
  const offCtx = off.getContext('2d', { willReadFrequently: true });

  const diag = { det: '未加载', pose: '未加载', detDims: '', poseDims: '' };

  function withTimeout(promise, ms, msg) {
    return Promise.race([
      promise,
      new Promise((_, rej) => setTimeout(() => rej(new Error(msg)), ms)),
    ]);
  }

  function initOrtEnv() {
    if (!window.ort) throw new Error('onnxruntime-web 未加载（检查网络/CDN）');
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/';
  }

  // 只加载检测模型（首屏用，体积更小、手机更容易加载成功）
  // 带下载进度的模型拉取（拿 ArrayBuffer，交给 ORT 创建 session）
  async function fetchModel(url, onProgress) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`${url} 加载失败：HTTP ${resp.status}`);
    const total = Number(resp.headers.get('content-length')) || 0;
    if (!resp.body || !resp.body.getReader) {
      const buf = await resp.arrayBuffer();
      if (onProgress) onProgress(1);
      return buf;
    }
    const reader = resp.body.getReader();
    const chunks = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      if (onProgress) onProgress(total ? received / total : 0);
    }
    const all = new Uint8Array(received);
    let off = 0;
    for (const c of chunks) { all.set(c, off); off += c.length; }
    return all.buffer;
  }

  async function loadDetect(onProgress) {
    initOrtEnv();
    const opts = { executionProviders: ['wasm'] };
    const buf = await fetchModel('models/phone.onnx', onProgress);
    detSession = await ort.InferenceSession.create(buf, opts);
    diag.det = `inputs: ${detSession.inputNames.join(', ')} | outputs: ${detSession.outputNames.join(', ')}`;
    return getDiagText();
  }

  // 懒加载姿态模型（真正要画骨架时再加载，减轻首屏内存/流量）
  async function loadPose(onProgress) {
    initOrtEnv();
    const opts = { executionProviders: ['wasm'] };
    const buf = await fetchModel('models/pose.onnx', onProgress);
    poseSession = await ort.InferenceSession.create(buf, opts);
    diag.pose = `inputs: ${poseSession.inputNames.join(', ')} | outputs: ${poseSession.outputNames.join(', ')}`;
    return getDiagText();
  }

  const hasPose = () => !!poseSession;

  async function load() {
    await loadDetect();
    await loadPose();
    return getDiagText();
  }

  function getDiagText() {
    return `[detect] ${diag.det}\n[detect dims] ${diag.detDims}\n[pose] ${diag.pose}\n[pose dims] ${diag.poseDims}`;
  }

  function srcSize(source) {
    const w = source.videoWidth || source.naturalWidth || source.width;
    const h = source.videoHeight || source.naturalHeight || source.height;
    return { w, h };
  }

  // letterbox：等比缩放 + 居中填充黑边，返回 CHW 归一化数据与还原参数
  function letterbox(source, imgsz) {
    const { w, h } = srcSize(source);
    const scale = Math.min(imgsz / w, imgsz / h);
    const nw = Math.round(w * scale);
    const nh = Math.round(h * scale);
    const padX = Math.floor((imgsz - nw) / 2);
    const padY = Math.floor((imgsz - nh) / 2);

    off.width = imgsz;
    off.height = imgsz;
    offCtx.fillStyle = '#000';
    offCtx.fillRect(0, 0, imgsz, imgsz);
    offCtx.drawImage(source, 0, 0, w, h, padX, padY, nw, nh);

    const pixels = offCtx.getImageData(0, 0, imgsz, imgsz).data;
    const area = imgsz * imgsz;
    const chw = new Float32Array(3 * area);
    for (let i = 0; i < area; i++) {
      chw[i] = pixels[i * 4] / 255;          // R
      chw[area + i] = pixels[i * 4 + 1] / 255; // G
      chw[2 * area + i] = pixels[i * 4 + 2] / 255; // B
    }
    return { data: chw, scale, padX, padY, imgsz, w, h };
  }

  // 把「模型输入坐标系下的像素坐标」还原到原图坐标
  function toOrig(v, pad, scale) {
    return (v - pad) / scale;
  }

  function firstTensor(out) {
    const key = Object.keys(out)[0];
    return { key, t: out[key] };
  }

  // 从通道索取值（兼容 [1,C,N] 与 [1,N,C] 两种布局）
  const at = (data, layout, n, c, C, N) =>
    (layout === 'CN') ? data[c * N + n] : data[n * C + c];

  // —— 检测后处理（自适应两种格式）——
  function decodeDetect(out, meta, minConf) {
    const { t } = firstTensor(out);
    const d = t.dims || [];
    diag.detDims = JSON.stringify(d);
    const data = t.data;
    const a = d[1], b = d[2];
    // 判定布局：C（通道数，单类=5；end2end=6）落在哪个轴上
    let layout, C, N;
    if (a === 5 || a === 6) { layout = 'CN'; C = a; N = b; }
    else if (b === 5 || b === 6) { layout = 'NC'; C = b; N = a; }
    else if (a < b) { layout = 'CN'; C = a; N = b; }
    else { layout = 'NC'; C = b; N = a; }

    const boxes = [];
    for (let i = 0; i < N; i++) {
      let x1, y1, x2, y2, score;
      if (C === 6 && layout === 'NC') {
        // end2end 输出：[x1,y1,x2,y2,score,cls]
        const o = i * 6;
        x1 = data[o]; y1 = data[o + 1]; x2 = data[o + 2]; y2 = data[o + 3];
        score = data[o + 4];
      } else {
        // 标准输出：cx,cy,w,h + 类别分数
        let cx = at(data, layout, i, 0, C, N);
        let cy = at(data, layout, i, 1, C, N);
        let bw = at(data, layout, i, 2, C, N);
        let bh = at(data, layout, i, 3, C, N);
        score = at(data, layout, i, 4, C, N);
        if (BOX_NORM) { const s = meta.imgsz; cx *= s; cy *= s; bw *= s; bh *= s; }
        x1 = cx - bw / 2; y1 = cy - bh / 2; x2 = cx + bw / 2; y2 = cy + bh / 2;
      }
      if (score < minConf) continue;
      boxes.push({
        x1: toOrig(x1, meta.padX, meta.scale), y1: toOrig(y1, meta.padY, meta.scale),
        x2: toOrig(x2, meta.padX, meta.scale), y2: toOrig(y2, meta.padY, meta.scale),
        score,
      });
    }
    return nms(boxes, NMS_IOU);
  }

  function iou(a, b) {
    const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
    const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
    const inter = ix * iy;
    const ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return ua > 0 ? inter / ua : 0;
  }

  function nms(boxes, iouTh) {
    boxes.sort((p, q) => q.score - p.score);
    const keep = [];
    for (const bx of boxes) {
      if (keep.every(k => iou(bx, k) < iouTh)) keep.push(bx);
    }
    return keep;
  }

  // 针对"人体对象"（带 .box/.kpts/.score）的 NMS，用于姿态去重
  function nmsPersons(persons, iouTh) {
    persons.sort((p, q) => q.score - p.score);
    const keep = [];
    for (const p of persons) {
      if (keep.every((k) => iou(p.box, k.box) < iouTh)) keep.push(p);
    }
    return keep;
  }

  async function detect(source, minConf = 0.1) {
    if (!detSession) throw new Error('检测模型未加载');
    const meta = letterbox(source, DETECT_IMGSZ);
    const feeds = {};
    feeds[detSession.inputNames[0]] = new ort.Tensor('float32', meta.data, [1, 3, DETECT_IMGSZ, DETECT_IMGSZ]);
    const out = await detSession.run(feeds);
    return decodeDetect(out, meta, minConf);
  }

  // —— 姿态后处理：标准输出 [1,56,N] / [1,N,56]（4框 + 1置信 + 17×3）——
  function decodePose(out, meta) {
    const { t } = firstTensor(out);
    const d = t.dims || [];
    diag.poseDims = JSON.stringify(d);
    const data = t.data;
    const a = d[1], b = d[2];
    const C = 56;
    let layout, N;
    if (a === C) { layout = 'CN'; N = b; }
    else if (b === C) { layout = 'NC'; N = a; }
    else { layout = 'CN'; N = b; }
    const g = (n, c) => at(data, layout, n, c, C, N);

    const persons = [];
    for (let i = 0; i < N; i++) {
      const score = g(i, 4);
      if (score < POSE_CONF) continue;
      let cx = g(i, 0), cy = g(i, 1), bw = g(i, 2), bh = g(i, 3);
      if (BOX_NORM) { const s = meta.imgsz; cx *= s; cy *= s; bw *= s; bh *= s; }
      const box = {
        x1: toOrig(cx - bw / 2, meta.padX, meta.scale), y1: toOrig(cy - bh / 2, meta.padY, meta.scale),
        x2: toOrig(cx + bw / 2, meta.padX, meta.scale), y2: toOrig(cy + bh / 2, meta.padY, meta.scale),
        score,
      };
      const kpts = [];
      for (let k = 0; k < 17; k++) {
        let kx = g(i, 5 + k * 3), ky = g(i, 6 + k * 3), kc = g(i, 7 + k * 3);
        if (BOX_NORM) { const s = meta.imgsz; kx *= s; ky *= s; }
        kpts.push({ x: toOrig(kx, meta.padX, meta.scale), y: toOrig(ky, meta.padY, meta.scale), c: kc });
      }
      persons.push({ box, kpts, score });
    }
    // 关键：同一人常被多个 anchor 重复预测，必须 NMS 去重，否则骨架会叠成一堆
    return nmsPersons(persons, POSE_NMS_IOU).slice(0, MAX_PERSONS);
  }

  async function pose(source) {
    if (!poseSession) throw new Error('姿态模型未加载');
    const meta = letterbox(source, POSE_IMGSZ);
    const feeds = {};
    feeds[poseSession.inputNames[0]] = new ort.Tensor('float32', meta.data, [1, 3, POSE_IMGSZ, POSE_IMGSZ]);
    const out = await poseSession.run(feeds);
    return decodePose(out, meta);
  }

  return { load, loadDetect, loadPose, hasPose, detect, pose, getDiagText };
})();
