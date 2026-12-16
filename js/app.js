/* app.js —— UI 逻辑 + 三模式输入 + 调试可视化 + 时间滤波
 * 依赖：Infer（infer.js）、DOM（index.html）
 */
(() => {
  const $ = (id) => document.getElementById(id);
  const stage = $('stage');
  const ctx = stage.getContext('2d');
  const video = $('video');
  const imageEl = $('image');
  const hint = $('hint');
  const banner = $('banner');

  // ---- 判定参数（与 Python 版 07_behavior_detection.py 对齐）----
  const WINDOW = 3.0;      // 滑动窗口（秒）
  const HIT_RATIO = 0.6;   // 窗口命中率阈值
  const MIN_SAMPLES = 5;   // 最少帧数
  const DIST_HAND = 1.5;   // 手腕→手机中心 < 1.5×框宽 → 手持
  const DIST_FACE = 3.0;   // 鼻子→手机中心 < 3.0×框宽 → 凑脸
  const KP_CONF = 0.3;     // 关键点可信度门槛
  const NEAR_CONF = 0.12;  // 手附近手机保留门槛（低，多检出）
  const FAR_CONF = 0.30;   // 远处手机保留门槛（高，少误检）
  const PROC_MS = 66;      // 每帧处理节流上限（约 15 FPS）

  // COCO-17 骨架连线 & 关键点索引
  const SKELETON = [
    [5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12],
    [11, 13], [13, 15], [12, 14], [14, 16], [0, 1], [0, 2], [1, 3], [2, 4],
  ];
  const NOSE = 0, LWRIST = 9, RWRIST = 10;

  let mode = 'idle';
  let rafId = 0;
  let stream = null;
  let busy = false;
  let modelsReady = false;
  let hist = [];
  let lastProc = 0;
  let fpsTimes = [];

  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

  function setHint(text) {
    if (text) { hint.textContent = text; hint.classList.remove('hidden'); }
    else hint.classList.add('hidden');
  }

  function sizeStage(w, h) {
    if (stage.width !== w || stage.height !== h) { stage.width = w; stage.height = h; }
  }

  // ---- 加载进度条（检测 / 关键点 两条常驻）----
  function updateBar(fillId, statusId, ratio, text, state) {
    const pct = Math.max(0, Math.min(1, ratio));
    $(fillId).style.width = (pct * 100).toFixed(0) + '%';
    const st = $(statusId);
    st.textContent = text;
    st.classList.remove('ok', 'fail');
    if (state === 'ok') st.classList.add('ok');
    if (state === 'fail') st.classList.add('fail');
  }

  let poseLoading = false;

  async function ensureModels() {
    if (modelsReady) return true;
    updateBar('detFill', 'detStatus', 0, '加载中…');
    try {
      await Infer.loadDetect((r) => updateBar('detFill', 'detStatus', r, '下载中'));
      updateBar('detFill', 'detStatus', 1, '已就绪 ✓', 'ok');
      $('diag').textContent = Infer.getDiagText();
      modelsReady = true;
      setHint(null);
      ensurePose(); // 检测就绪后，自动后台加载关键点模型
      return true;
    } catch (e) {
      updateBar('detFill', 'detStatus', 0, '失败', 'fail');
      $('diag').textContent = '检测模型加载失败：' + e.message;
      setHint('检测模型加载失败，请查看右侧「模型诊断」中的原因');
      return false;
    }
  }

  // 姿态模型懒加载：不阻塞主流程，加载好后再画骨架
  async function ensurePose() {
    if (Infer.hasPose() || poseLoading) return;
    poseLoading = true;
    updateBar('poseFill', 'poseStatus', 0, '加载中…');
    try {
      await Infer.loadPose((r) => updateBar('poseFill', 'poseStatus', r, '下载中'));
      updateBar('poseFill', 'poseStatus', 1, '已就绪 ✓', 'ok');
      $('diag').textContent = Infer.getDiagText();
    } catch (e) {
      updateBar('poseFill', 'poseStatus', 0, '失败', 'fail');
      $('diag').textContent = '姿态模型加载失败：' + e.message;
      setHint('关键点模型未就绪，仅显示手机框');
    } finally {
      poseLoading = false;
    }
  }

  // ---- 绘制 ----
  function label(text, x, y, color) {
    ctx.font = '600 13px "Segoe UI", "Microsoft YaHei", sans-serif';
    const w = ctx.measureText(text).width + 10;
    ctx.fillStyle = color;
    ctx.fillRect(x, Math.max(0, y - 18), w, 18);
    ctx.fillStyle = '#04140b';
    ctx.fillText(text, x + 5, Math.max(13, y - 5));
  }

  function drawBoxes(boxes) {
    ctx.lineWidth = 3;
    ctx.strokeStyle = '#28d17c';
    for (const b of boxes) {
      ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
      label(`phone ${b.score.toFixed(2)}`, b.x1, b.y1, '#28d17c');
    }
  }

  function drawSkeleton(kpts) {
    ctx.lineWidth = 2;
    ctx.strokeStyle = 'rgba(53,208,224,0.9)';
    for (const [a, b] of SKELETON) {
      const p = kpts[a], q = kpts[b];
      if (p && q && p.c > KP_CONF && q.c > KP_CONF) {
        ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke();
      }
    }
    for (const k of kpts) {
      if (k.c > KP_CONF) {
        ctx.beginPath(); ctx.arc(k.x, k.y, 3, 0, Math.PI * 2);
        ctx.fillStyle = '#35d0e0'; ctx.fill();
      }
    }
  }

  function drawRelLine(x1, y1, x2, y2, color, lw = 2) {
    ctx.lineWidth = lw;
    ctx.strokeStyle = color;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  }

  // 画全部标注，返回本帧是否"命中玩手机"
  function annotate(boxes, persons) {
    drawBoxes(boxes);
    let hit = false;
    for (const p of persons) {
      drawSkeleton(p.kpts);
      const nose = p.kpts[NOSE];
      const wrists = [p.kpts[LWRIST], p.kpts[RWRIST]].filter((k) => k && k.c > KP_CONF);
      for (const b of boxes) {
        const cx = (b.x1 + b.x2) / 2, cy = (b.y1 + b.y2) / 2, bw = b.x2 - b.x1;
        // 黄线：取离手机最近的手腕，总是画；命中时更亮更粗
        let bestW = null, bestD = Infinity;
        for (const w of wrists) {
          const d = dist(w, { x: cx, y: cy });
          if (d < bestD) { bestD = d; bestW = w; }
        }
        if (bestW) {
          const near = bestD < DIST_HAND * bw;
          if (near) hit = true;
          drawRelLine(bestW.x, bestW.y, cx, cy,
            near ? 'rgba(255,210,63,0.95)' : 'rgba(255,210,63,0.4)', near ? 4.5 : 3);
        }
        // 红线：鼻子→手机中心，总是画；命中时更亮更粗
        if (nose && nose.c > KP_CONF) {
          const nearF = dist(nose, { x: cx, y: cy }) < DIST_FACE * bw;
          if (nearF) hit = true;
          drawRelLine(nose.x, nose.y, cx, cy,
            nearF ? 'rgba(255,84,112,0.95)' : 'rgba(255,84,112,0.4)', nearF ? 4.5 : 3);
        }
      }
    }
    return hit;
  }

  // 收集所有人体中"可信"的手腕点
  function collectWrists(persons) {
    const wrists = [];
    for (const p of persons) {
      for (const k of [p.kpts[LWRIST], p.kpts[RWRIST]]) {
        if (k && k.c > KP_CONF) wrists.push(k);
      }
    }
    return wrists;
  }

  // 空间自适应门槛：靠近任一手腕的框用低门槛，否则用高门槛
  function spatialFilter(boxes, persons) {
    const wrists = collectWrists(persons);
    if (!wrists.length) return boxes.filter((b) => b.score >= 0.2); // 姿态未就绪时用统一门槛
    return boxes.filter((b) => {
      const cx = (b.x1 + b.x2) / 2, cy = (b.y1 + b.y2) / 2, bw = b.x2 - b.x1;
      const near = wrists.some((w) => dist(w, { x: cx, y: cy }) < DIST_HAND * bw);
      return b.score >= (near ? NEAR_CONF : FAR_CONF);
    });
  }

  function showStatus(boxes, persons, ratio, playing, n) {
    $('statPhone').textContent = `手机数量：${boxes.length}　人体：${persons.length}`;
    $('statFps').textContent = `FPS：${fpsTimes.length}`;
    $('statRatio').textContent = `窗口命中率：${n ? Math.round(ratio * 100) + '%' : '—'}`;
    $('statDecision').textContent = `判定：${playing ? '玩手机' : '正常'}`;
    banner.className = 'decision-banner';
    if (playing) {
      banner.textContent = 'WARNING: PLAYING PHONE!';
      banner.classList.add('show', 'playing');
    } else if (n >= MIN_SAMPLES) {
      banner.textContent = 'OK';
      banner.classList.add('show', 'ok');
    }
    void boxes; void persons;
  }

  function pushHist(nowSec, hit) {
    hist.push({ t: nowSec, hit });
    while (hist.length && hist[0].t < nowSec - WINDOW) hist.shift();
  }

  function evalWindow() {
    const n = hist.length;
    const hits = hist.filter((h) => h.hit).length;
    const ratio = n ? hits / n : 0;
    return { n, ratio, playing: n >= MIN_SAMPLES && ratio >= HIT_RATIO };
  }

  function updateFps(now) {
    fpsTimes.push(now);
    while (fpsTimes.length && fpsTimes[0] < now - 1000) fpsTimes.shift();
  }

  // ---- 循环处理（视频 / 摄像头）----
  async function processFrame(now) {
    if (busy || !video.videoWidth) return;
    busy = true;
    try {
      sizeStage(video.videoWidth, video.videoHeight);
      ctx.drawImage(video, 0, 0, stage.width, stage.height);
      ensurePose();
      const persons = Infer.hasPose() ? await Infer.pose(stage) : [];
      const raw = await Infer.detect(stage, 0.1);
      const boxes = spatialFilter(raw, persons);
      const hit = annotate(boxes, persons);
      updateFps(now);
      pushHist(now / 1000, hit);
      const w = evalWindow();
      showStatus(boxes, persons, w.ratio, w.playing, w.n);
      $('diag').textContent = Infer.getDiagText();
    } catch (e) {
      setHint('推理出错：' + e.message);
    } finally {
      busy = false;
    }
  }

  function loop(now) {
    rafId = requestAnimationFrame(loop);
    if (mode !== 'video' && mode !== 'camera') return;
    if (now - lastProc < PROC_MS) return;
    lastProc = now;
    processFrame(now);
  }

  // ---- 图片单帧 ----
  async function runImage() {
    sizeStage(imageEl.naturalWidth, imageEl.naturalHeight);
    ctx.drawImage(imageEl, 0, 0, stage.width, stage.height);
    try {
      ensurePose();
      const persons = Infer.hasPose() ? await Infer.pose(stage) : [];
      const raw = await Infer.detect(stage, 0.1);
      const boxes = spatialFilter(raw, persons);
      const hit = annotate(boxes, persons);
      showStatus(boxes, persons, hit ? 1 : 0, hit, MIN_SAMPLES);
      $('diag').textContent = Infer.getDiagText();
    } catch (e) {
      setHint('推理出错：' + e.message);
    }
  }

  // ---- 停止所有 ----
  function stopAll() {
    cancelAnimationFrame(rafId);
    rafId = 0;
    if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
    video.pause();
    video.srcObject = null;
    mode = 'idle';
    busy = false;
    $('btnStop').disabled = true;
    banner.className = 'decision-banner';
  }

  // ---- 事件绑定 ----
  $('btnImage').onclick = () => $('fileImage').click();
  $('btnVideo').onclick = () => $('fileVideo').click();
  $('btnStop').onclick = () => { stopAll(); setHint('已停止，请重新选择来源'); };

  $('fileImage').onchange = async (e) => {
    const f = e.target.files[0]; if (!f) return;
    if (!(await ensureModels())) { setHint('模型未就绪，无法处理；请看右侧诊断'); return; }
    stopAll();
    mode = 'image';
    $('btnStop').disabled = false;
    imageEl.onload = () => runImage();
    imageEl.src = URL.createObjectURL(f);
  };

  $('fileVideo').onchange = async (e) => {
    const f = e.target.files[0]; if (!f) return;
    if (!(await ensureModels())) { setHint('模型未就绪，无法处理；请看右侧诊断'); return; }
    stopAll();
    mode = 'video';
    hist = [];
    video.srcObject = null;
    video.src = URL.createObjectURL(f);
    video.loop = false;
    $('btnStop').disabled = false;
    try { await video.play(); } catch (err) { setHint('视频播放失败：' + err.message); return; }
    setHint(null);
    lastProc = 0;
    rafId = requestAnimationFrame(loop);
  };

  $('btnCamera').onclick = async () => {
    if (!(await ensureModels())) { setHint('模型未就绪，无法处理；请看右侧诊断'); return; }
    stopAll();
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false,
      });
      video.srcObject = stream;
      await video.play();
      mode = 'camera';
      hist = [];
      lastProc = 0;
      $('btnStop').disabled = false;
      setHint(null);
      rafId = requestAnimationFrame(loop);
    } catch (e) {
      setHint('无法打开摄像头：' + e.message + '（需 https 或 localhost，并允许权限）');
    }
  };

  // 启动即尝试加载模型（失败用户仍可看到诊断）
  ensureModels();
})();
