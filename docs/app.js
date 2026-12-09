/* Page logic: read a photo, run ANPR, draw the plate crop in the corner. */
(function () {
  'use strict';

  var MAX_SIDE = 4096;            // a phone photo bigger than this is kept, only capped for the canvas
  var STORE_KEY = 'amin-plates';

  var el = {
    gal: document.getElementById('gal'),
    cam: document.getElementById('cam'),
    status: document.getElementById('status'),
    out: document.getElementById('out'),
    previewWrap: document.getElementById('preview-wrap'),
    result: document.getElementById('result'),
    readText: document.getElementById('read-text'),
    unsure: document.getElementById('unsure-text'),
    verdictText: document.getElementById('verdict-text'),
    meta: document.getElementById('meta'),
    plateCanvas: document.getElementById('plate-canvas'),
    download: document.getElementById('download'),
    list: document.getElementById('list'),
    saveList: document.getElementById('save-list'),
    listMeta: document.getElementById('list-meta')
  };

  var model = null, lastResult = null, lastImage = null;

  function setStatus(msg, isError) {
    el.status.textContent = msg;
    el.status.className = 'status' + (isError ? ' error' : '');
  }

  function loadList() {
    var raw = '';
    try { raw = localStorage.getItem(STORE_KEY) || ''; } catch (e) { raw = ''; }
    var plates = raw.split(/[\n,،;]+/).map(function (s) { return s.trim(); }).filter(Boolean);
    el.list.value = plates.join('\n');
    showListMeta(plates.length);
    return plates;
  }

  function showListMeta(n) {
    el.listMeta.textContent = n ? ('عندك ' + n + ' لوحة محفوظة على الجهاز ده.') : 'مفيش لوحة محفوظة لسه.';
  }

  function saveList() {
    var plates = el.list.value.split(/[\n,،;]+/).map(function (s) { return s.trim(); }).filter(Boolean);
    try { localStorage.setItem(STORE_KEY, plates.join('\n')); } catch (e) {
      setStatus('المتصفح رافض يخزن القايمة.', true);
    }
    showListMeta(plates.length);
    if (lastResult) {
      var v = ANPR.matchList(lastResult.read ? lastResult.read.textLatin : '', plates);
      paintVerdict(lastResult, v);
    }
  }

  /* --------------------------------------------------------------- photo */

  function handleFile(file) {
    if (!file) return;
    setStatus('بقرأ الصورة...');
    var bitmap;
    createImageBitmap(file).then(function (bmp) {
      bitmap = bmp;
      var w = bmp.width, h = bmp.height;
      var s = Math.min(1, MAX_SIDE / Math.max(w, h));
      var cw = Math.round(w * s), ch = Math.round(h * s);
      var src = document.createElement('canvas');
      src.width = cw; src.height = ch;
      var sctx = src.getContext('2d');
      sctx.drawImage(bmp, 0, 0, cw, ch);
      var data = sctx.getImageData(0, 0, cw, ch);
      lastImage = { canvas: src, w: cw, h: ch, scale: s };
      setStatus('بدوّر على اللوحة وأقرأ الرقم... (الصورة ' + cw + '×' + ch + ')');
      return new Promise(function (resolve) {
        setTimeout(function () {
          resolve(ANPR.readPlate(data.data, cw, ch, model));
        }, 30);
      });
    }).then(function (res) {
      lastResult = res;
      var plates = el.list.value.split(/[\n,،;]+/).map(function (s) { return s.trim(); }).filter(Boolean);
      paint(res, ANPR.matchList(res.read ? res.read.textLatin : '', plates));
      setStatus(res.found ? 'خلصت.' : 'مفيش لوحة واضحة في الصورة. جرّب صورة تانية أو قرّب شوية.');
    }).catch(function (e) {
      setStatus('حصلت مشكلة: ' + e.message, true);
      if (window.console) console.error(e);
    });
  }

  /* -------------------------------------------------------------- drawing */

  function rectCorners(rect) {
    var c = Math.cos(rect.angle), s = Math.sin(rect.angle);
    var hw = rect.rw / 2, hh = rect.rh / 2;
    return [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]].map(function (p) {
      return [rect.cx + p[0] * c - p[1] * s, rect.cy + p[0] * s + p[1] * c];
    });
  }

  function plateCanvas(plate) {
    var c = document.createElement('canvas');
    c.width = plate.w; c.height = plate.h;
    var ctx = c.getContext('2d');
    var img = ctx.createImageData(plate.w, plate.h);
    img.data.set(plate.rgba);
    ctx.putImageData(img, 0, 0);
    return c;
  }

  var VERDICTS = {
    no_list: { text: 'مفيش بيانات لسه', cls: 'warn', colour: '#8a5a00' },
    in_list: { text: 'في بياناتك', cls: 'ok', colour: '#1f7a4d' },
    close: { text: 'مش في بياناتك، بس قريب من', cls: 'warn', colour: '#8a5a00' },
    not_in_list: { text: 'مش في بياناتك', cls: 'bad', colour: '#a33a2b' },
    no_read: { text: 'مقدرتش أقرأ الرقم', cls: 'bad', colour: '#a33a2b' }
  };

  var UNSURE = 0.55;   // below this the digits are marked as not certain
  var GUESS = 0.15;    // below this the number is a guess, not a read

  function verdictOf(res, v) {
    var state = res.found ? (v.state || 'no_read') : 'no_plate';
    if (state === 'no_plate') return { text: 'مفيش لوحة واضحة في الصورة', cls: 'bad', colour: '#a33a2b' };
    if (res.read && res.read.minScore < GUESS && state !== 'in_list') {
      return { text: 'القراءة مش واضحة، فمش هقدر أقولك إنها في بياناتك ولا لأ', cls: 'bad', colour: '#a33a2b' };
    }
    if (res.read && (res.read.textLatin || '').length > 4 && state !== 'in_list') {
      return { text: 'القراءة مش مؤكدة، فمش هقدر أقولك إنها في بياناتك ولا لأ', cls: 'bad', colour: '#a33a2b' };
    }
    var info = VERDICTS[state] || VERDICTS.no_read;
    var out = { text: info.text, cls: info.cls, colour: info.colour };
    if (state === 'close' && v.near && v.near.length) out.text = info.text + ': ' + v.near[0].digits;
    if (state === 'not_in_list' && res.read && res.read.minScore < 0.5) {
      out.text = 'مش في بياناتك (القراءة مش مضمونة)';
    }
    return out;
  }

  function paint(res, v) {
    var W = lastImage.w, H = lastImage.h;
    var out = el.out;
    out.width = W; out.height = H;
    var ctx = out.getContext('2d');
    ctx.drawImage(lastImage.canvas, 0, 0);

    var unit = Math.max(1, W / 420);       // text and line sizes follow the photo size
    var verdict = verdictOf(res, v);

    if (res.found && res.rect) {
      var corners = rectCorners(res.rect);
      ctx.save();
      ctx.strokeStyle = '#00d24a';
      ctx.lineWidth = Math.max(2, 3 * unit);
      ctx.beginPath();
      ctx.moveTo(corners[0][0], corners[0][1]);
      for (var i = 1; i < corners.length; i++) ctx.lineTo(corners[i][0], corners[i][1]);
      ctx.closePath();
      ctx.stroke();
      ctx.restore();
      drawInset(ctx, res, verdict, v, W, H, unit);
    }
    paintTexts(res, v, verdict);
    el.previewWrap.classList.remove('hidden');

    var pc = el.plateCanvas;
    if (res.found && res.plate) {
      var crop = plateCanvas(res.plate);
      var maxW = 520, s = Math.min(1, maxW / crop.width);
      pc.width = Math.round(crop.width * s);
      pc.height = Math.round(crop.height * s);
      var pctx = pc.getContext('2d');
      pctx.drawImage(crop, 0, 0, pc.width, pc.height);
      el.plateCanvas.style.display = 'block';
    } else {
      el.plateCanvas.style.display = 'none';
    }
  }

  /* The plate crop, in the corner of the photo, with the number and the verdict. */
  function drawInset(ctx, res, verdict, v, W, H, unit) {
    var crop = plateCanvas(res.plate);
    var pad = Math.round(6 * unit);
    var boxW = Math.round(Math.min(Math.max(W * 0.30, 140), W * 0.5));
    var ar = crop.height / crop.width;
    var plateW = boxW - 2 * pad;
    var plateH = Math.round(plateW * ar);
    var textH = Math.round(58 * unit);
    var boxH = plateH + textH + 2 * pad;
    if (boxH > H - 2 * pad) {
      var k = (H - 2 * pad) / boxH;
      boxW = Math.round(boxW * k); plateW = boxW - 2 * pad;
      plateH = Math.round(plateW * ar); boxH = plateH + textH + 2 * pad;
    }
    var x0 = W - boxW - pad * 2, y0 = pad * 2;
    var number = res.read ? res.read.textLatin : '';
    var shaky = !!(res.read && (res.read.minScore < UNSURE || (res.read.textLatin || '').length > 4));
    if (res.read && res.read.minScore < GUESS) number = number + '?';
    var line = verdict.colour === '#1f7a4d' ? '#6bffa0'
      : (verdict.colour === '#a33a2b' ? '#ff9b8c' : '#ffd27a');
    if (shaky) line = '#ffd27a';

    function fit(text, maxW, base, weight) {
      var size = base;
      do {
        ctx.font = weight + ' ' + Math.round(size) + 'px system-ui, -apple-system, Arial, sans-serif';
        if (ctx.measureText(text).width <= maxW || size <= base * 0.4) break;
        size -= Math.max(1, unit * 0.5);
      } while (true);
      return Math.round(size);
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(x0, y0, boxW, boxH);
    ctx.clip();
    ctx.fillStyle = 'rgba(0,0,0,0.62)';
    ctx.fillRect(x0, y0, boxW, boxH);
    ctx.drawImage(crop, x0 + pad, y0 + pad, plateW, plateH);
    ctx.strokeStyle = 'rgba(255,255,255,0.9)';
    ctx.lineWidth = Math.max(1, unit);
    ctx.strokeRect(x0 + pad, y0 + pad, plateW, plateH);

    // the caption strip stays opaque so the photo behind it cannot fight the words
    ctx.fillStyle = 'rgba(0,0,0,0.88)';
    ctx.fillRect(x0, y0 + pad + plateH, boxW, boxH - pad - plateH);

    ctx.strokeStyle = verdict.colour === '#1f7a4d' ? '#00d24a'
      : (verdict.colour === '#a33a2b' ? '#ff4433' : '#ffbb33');
    ctx.lineWidth = Math.max(2, 3 * unit);
    ctx.strokeRect(x0, y0, boxW, boxH);

    ctx.textAlign = 'right';
    ctx.textBaseline = 'alphabetic';
    var maxTextW = plateW;
    ctx.fillStyle = '#ffffff';
    fit(number || '-', maxTextW, 30 * unit, '700');
    ctx.fillText(number || '-', x0 + boxW - pad, y0 + pad + plateH + Math.round(34 * unit));
    ctx.fillStyle = line;
    var label = shortLabel(res, v);
    fit(label, maxTextW, 18 * unit, '600');
    ctx.fillText(label, x0 + boxW - pad, y0 + pad + plateH + Math.round(54 * unit));
    ctx.restore();
  }

  /* The inset is small: it gets a short label, never the full sentence from the card. */
  function shortLabel(res, v) {
    if (!res.found) return '';
    if (res.read && (res.read.minScore < UNSURE || (res.read.textLatin || '').length > 4)) return 'قراءة مش مؤكدة';
    var state = v.state || 'no_read';
    if (state === 'in_list') return 'في بياناتك';
    if (state === 'not_in_list') return 'مش في بياناتك';
    if (state === 'close') return (v.near && v.near.length) ? ('قريب من ' + v.near[0].digits) : 'قريب من رقم عندك';
    if (state === 'no_list') return 'مفيش بيانات لسه';
    return 'مقدرتش أقرأ';
  }

  function paintTexts(res, v, verdict) {
    el.result.classList.remove('hidden', 'ok', 'bad', 'warn');
    el.result.classList.add(verdict.cls);
    el.readText.textContent = res.read ? (res.read.textLatin || '-') : '-';
    var len = res.read ? (res.read.textLatin || '').length : 0;
    var shaky = !!(res.found && res.read && (res.read.minScore < UNSURE || len > 4));
    el.readText.className = 'read' + (shaky ? ' shaky' : '');
    if (shaky) {
      el.unsure.classList.remove('hidden');
      el.unsure.textContent = len > 4
        ? 'البرنامج قرأ أرقام زيادة عن الطبيعي، فالقراءة مش مؤكدة. بص على القصاصة واقرأها بنفسك.'
        : (res.read.minScore < GUESS
          ? 'الرقم ده تخمين مش قراءة مضمونة. جرّب صورة أقرب وأوضح للوحة.'
          : 'القراءة مش مؤكدة، راجع الرقم بنفسك قبل ما تعتمد عليه.');
    } else {
      el.unsure.classList.add('hidden');
      el.unsure.textContent = '';
    }
    el.verdictText.textContent = verdict.text;
    el.verdictText.className = 'verdict ' + verdict.cls;
    var bits = [];
    if (res.found) {
      bits.push('دقة الصورة ' + lastImage.w + '×' + lastImage.h);
      bits.push('القصاصة ' + res.plate.w + '×' + res.plate.h);
      if (res.read) bits.push('أقل ثقة في رقم ' + res.read.minScore.toFixed(2));
      if (v.size) bits.push('قايمتك فيها ' + v.size + ' لوحة');
      bits.push('الوقت ' + (res.timing.total / 1000).toFixed(1) + ' ثانية');
    }
    el.meta.textContent = bits.join(' · ');
  }

  function paintVerdict(res, v) {
    paint(res, v);
  }

  function download() {
    if (!lastResult || !lastImage) return;
    el.out.toBlob(function (blob) {
      var a = document.createElement('a');
      var name = (lastResult.read && lastResult.read.textLatin) ? lastResult.read.textLatin : 'plate';
      a.href = URL.createObjectURL(blob);
      a.download = 'plate-' + name + '.png';
      a.click();
      setTimeout(function () { URL.revokeObjectURL(a.href); }, 4000);
    }, 'image/png');
  }

  /* ----------------------------------------------------------------- boot */

  function init() {
    loadList();
    el.gal.addEventListener('change', function (e) { handleFile(e.target.files[0]); });
    el.cam.addEventListener('change', function (e) { handleFile(e.target.files[0]); });
    el.saveList.addEventListener('click', saveList);
    el.download.addEventListener('click', download);
    setStatus('بحمّل الموديل...');
    fetch('model.json').then(function (r) { return r.json(); }).then(function (json) {
      model = ANPR.loadModel(json);
      setStatus('جاهز. اختار صورة من المعرض أو صوّر العربية.');
    }).catch(function (e) {
      setStatus('مش قادر أحمّل model.json: ' + e.message, true);
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
