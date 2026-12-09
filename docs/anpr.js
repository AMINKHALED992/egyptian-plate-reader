/* Egyptian plate reader in the browser: detection, glyph segmentation and the
 * same small CNN as the Python pipeline, in plain JavaScript with no libraries.
 *
 *   ANPR.loadModel(json)            -> model
 *   ANPR.readPlate(rgba, w, h, model) -> result
 *
 * rgba is the photo at its own resolution, as a Uint8ClampedArray (RGBA order).
 * The photo is searched at a capped working size for speed, then the winning
 * plate is cropped, straightened, segmented and read again at the photo's full
 * resolution, so the crop that ends up in the corner keeps its detail.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.ANPR = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var WORK_SIDE = 1000;      // detection size, same as preprocess.MAX_SIDE in Python
  var MIN_ASPECT = 1.7, MAX_ASPECT = 7.0;

  /* ---------------------------------------------------------------- pixels */

  function toGray(rgba, w, h) {
    var g = new Float32Array(w * h);
    for (var i = 0, j = 0; i < g.length; i++, j += 4) {
      g[i] = 0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2];
    }
    return g;
  }

  function resizeGray(src, sw, sh, dw, dh) {
    var out = new Float32Array(dw * dh);
    var xs = new Float64Array(dw), ys = new Float64Array(dh), x, y;
    for (x = 0; x < dw; x++) { var sx = (x + 0.5) * sw / dw - 0.5; xs[x] = clamp(sx, 0, sw - 1); }
    for (y = 0; y < dh; y++) { var sy = (y + 0.5) * sh / dh - 0.5; ys[y] = clamp(sy, 0, sh - 1); }
    for (y = 0; y < dh; y++) {
      var y0 = Math.floor(ys[y]), y1 = Math.min(y0 + 1, sh - 1), wy = ys[y] - y0;
      for (x = 0; x < dw; x++) {
        var x0 = Math.floor(xs[x]), x1 = Math.min(x0 + 1, sw - 1), wx = xs[x] - x0;
        var a = src[y0 * sw + x0], b = src[y0 * sw + x1];
        var c = src[y1 * sw + x0], d = src[y1 * sw + x1];
        out[y * dw + x] = (a * (1 - wx) + b * wx) * (1 - wy) + (c * (1 - wx) + d * wx) * wy;
      }
    }
    return out;
  }

  function resizeRGBA(src, sw, sh, dw, dh) {
    var out = new Uint8ClampedArray(dw * dh * 4);
    var xs = new Float64Array(dw), ys = new Float64Array(dh), x, y, c;
    for (x = 0; x < dw; x++) { var sx = (x + 0.5) * sw / dw - 0.5; xs[x] = clamp(sx, 0, sw - 1); }
    for (y = 0; y < dh; y++) { var sy = (y + 0.5) * sh / dh - 0.5; ys[y] = clamp(sy, 0, sh - 1); }
    for (y = 0; y < dh; y++) {
      var y0 = Math.floor(ys[y]), y1 = Math.min(y0 + 1, sh - 1), wy = ys[y] - y0;
      for (x = 0; x < dw; x++) {
        var x0 = Math.floor(xs[x]), x1 = Math.min(x0 + 1, sw - 1), wx = xs[x] - x0;
        var i00 = (y0 * sw + x0) * 4, i01 = (y0 * sw + x1) * 4;
        var i10 = (y1 * sw + x0) * 4, i11 = (y1 * sw + x1) * 4;
        var o = (y * dw + x) * 4;
        for (c = 0; c < 3; c++) {
          var top = src[i00 + c] * (1 - wx) + src[i01 + c] * wx;
          var bot = src[i10 + c] * (1 - wx) + src[i11 + c] * wx;
          out[o + c] = top * (1 - wy) + bot * wy;
        }
        out[o + 3] = 255;
      }
    }
    return out;
  }

  function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }

  /* ------------------------------------------------------------ thresholds */

  function histogram(values, scale) {
    var hist = new Float64Array(256);
    for (var i = 0; i < values.length; i++) {
      var v = Math.round(values[i] * (scale || 1));
      hist[clamp(v, 0, 255)]++;
    }
    return hist;
  }

  /* Otsu on a 256-bin histogram; returns the threshold in the same units. */
  function otsu(hist) {
    var total = 0, i;
    for (i = 0; i < 256; i++) total += hist[i];
    if (!total) return 128;
    var sum = 0;
    for (i = 0; i < 256; i++) sum += i * hist[i];
    var sumB = 0, wB = 0, best = 0, bestVar = -1;
    for (i = 0; i < 256; i++) {
      wB += hist[i];
      if (!wB) continue;
      var wF = total - wB;
      if (!wF) break;
      sumB += i * hist[i];
      var mB = sumB / wB, mF = (sum - sumB) / wF;
      var between = wB * wF * (mB - mF) * (mB - mF);
      if (between > bestVar) { bestVar = between; best = i; }
    }
    return best;
  }

  /* ---------------------------------------------------------- morphology */
  /* Rectangular dilate / erode, done as two separable sliding-window passes. */

  function slideH(src, w, h, k, isMax) {
    var out = new Uint8Array(w * h), half = (k / 2) | 0, dq = new Int32Array(w), y, x, head, tail;
    for (y = 0; y < h; y++) {
      head = 0; tail = 0;
      var row = y * w;
      for (x = 0; x < w + half; x++) {
        if (x < w) {
          while (tail > head && ((isMax ? src[row + dq[tail - 1]] <= src[row + x]
                                          : src[row + dq[tail - 1]] >= src[row + x]))) tail--;
          dq[tail++] = x;
        }
        var cx = x - half;
        if (cx >= 0) {
          while (dq[head] < cx - half) head++;
          out[row + cx] = src[row + dq[head]];
        }
      }
    }
    return out;
  }

  function slideV(src, w, h, k, isMax) {
    var out = new Uint8Array(w * h), half = (k / 2) | 0, dq = new Int32Array(h), x, y, head, tail;
    for (x = 0; x < w; x++) {
      head = 0; tail = 0;
      for (y = 0; y < h + half; y++) {
        if (y < h) {
          while (tail > head && ((isMax ? src[dq[tail - 1] * w + x] <= src[y * w + x]
                                          : src[dq[tail - 1] * w + x] >= src[y * w + x]))) tail--;
          dq[tail++] = y;
        }
        var cy = y - half;
        if (cy >= 0) {
          while (dq[head] < cy - half) head++;
          out[cy * w + x] = src[dq[head] * w + x];
        }
      }
    }
    return out;
  }

  function dilate(mask, w, h, kw, kh) {
    var m = kw > 1 ? slideH(mask, w, h, kw, true) : mask;
    return kh > 1 ? slideV(m, w, h, kh, true) : m;
  }

  function erode(mask, w, h, kw, kh) {
    var m = kw > 1 ? slideH(mask, w, h, kw, false) : mask;
    return kh > 1 ? slideV(m, w, h, kh, false) : m;
  }

  function close(mask, w, h, kw, kh) { return erode(dilate(mask, w, h, kw, kh), w, h, kw, kh); }
  function open(mask, w, h, kw, kh) { return dilate(erode(mask, w, h, kw, kh), w, h, kw, kh); }
  /* ------------------------------------------------------- connected parts */
  /* 8-connected components with a stack flood fill; returns stats and labels. */
  function components(mask, w, h, minArea) {
    var labels = new Int32Array(w * h), stats = [], stack = new Int32Array(w * h);
    var label = 0, i, x, y;
    for (i = 0; i < mask.length; i++) {
      if (!mask[i] || labels[i]) continue;
      label++;
      var sp = 0, area = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
      var x0 = w, x1 = 0, y0 = h, y1 = 0;
      stack[sp++] = i; labels[i] = label;
      while (sp) {
        var p = stack[--sp], px = p % w, py = (p - px) / w;
        area++; sx += px; sy += py; sxx += px * px; syy += py * py; sxy += px * py;
        if (px < x0) x0 = px; if (px > x1) x1 = px;
        if (py < y0) y0 = py; if (py > y1) y1 = py;
        for (var dy = -1; dy <= 1; dy++) {
          var ny = py + dy;
          if (ny < 0 || ny >= h) continue;
          for (var dx = -1; dx <= 1; dx++) {
            var nx = px + dx;
            if (nx < 0 || nx >= w) continue;
            var q = ny * w + nx;
            if (mask[q] && !labels[q]) { labels[q] = label; stack[sp++] = q; }
          }
        }
      }
      if (area < (minArea || 1)) { stats.push(null); continue; }
      var bw = x1 - x0 + 1, bh = y1 - y0 + 1;
      var mx = sx / area, my = sy / area;
      var vx = sxx / area - mx * mx, vy = syy / area - my * my, cv = sxy / area - mx * my;
      var tr = vx + vy, det = vx * vy - cv * cv;
      var disc = Math.sqrt(Math.max(0, tr * tr / 4 - det));
      var l1 = tr / 2 + disc, l2 = Math.max(0, tr / 2 - disc);
      stats.push({ label: label, area: area, x: x0, y: y0, w: bw, h: bh,
                   cx: mx, cy: my,
                   angle: 0.5 * Math.atan2(2 * cv, vx - vy),
                   rw: Math.sqrt(Math.max(1, 12 * l1)), rh: Math.sqrt(Math.max(1, 12 * l2)) });
    }
    return { labels: labels, stats: stats.filter(Boolean) };
  }

  /* --------------------------------------------------------------- masks */

  function grayClahe(gray, w, h) {
    // Tile histogram equalisation (CLAHE-lite): 8x8 tiles, clip 2x, bilinear join.
    var tiles = 8, tw = Math.ceil(w / tiles), th = Math.ceil(h / tiles);
    var maps = [], tx, ty, i;
    for (ty = 0; ty < tiles; ty++) {
      for (tx = 0; tx < tiles; tx++) {
        var hist = new Float64Array(256), count = 0;
        var xa = tx * tw, xb = Math.min(w, xa + tw), ya = ty * th, yb = Math.min(h, ya + th);
        for (var y = ya; y < yb; y++) for (var x = xa; x < xb; x++) { hist[gray[y * w + x] | 0]++; count++; }
        var limit = count ? (2 * count / 256) : 0, excess = 0;
        for (i = 0; i < 256; i++) if (hist[i] > limit) { excess += hist[i] - limit; hist[i] = limit; }
        if (count) for (i = 0; i < 256; i++) hist[i] += excess / 256;
        var cdf = new Float64Array(256), acc = 0;
        for (i = 0; i < 256; i++) { acc += hist[i]; cdf[i] = count ? 255 * acc / count : i; }
        maps.push(cdf);
      }
    }
    var out = new Float32Array(w * h);
    for (var yy = 0; yy < h; yy++) {
      var fy = clamp((yy / th) - 0.5, 0, tiles - 1.001), ty0 = Math.floor(fy), wy = fy - ty0;
      for (var xx = 0; xx < w; xx++) {
        var fx = clamp((xx / tw) - 0.5, 0, tiles - 1.001), tx0 = Math.floor(fx), wx = fx - tx0;
        var v = gray[yy * w + xx] | 0;
        var c00 = maps[ty0 * tiles + tx0][v], c01 = maps[ty0 * tiles + tx0 + 1][v];
        var c10 = maps[(ty0 + 1) * tiles + tx0][v], c11 = maps[(ty0 + 1) * tiles + tx0 + 1][v];
        out[yy * w + xx] = (c00 * (1 - wx) + c01 * wx) * (1 - wy) + (c10 * (1 - wx) + c11 * wx) * wy;
      }
    }
    return out;
  }

  function whiteMask(rgba, w, h) {
    var m = new Uint8Array(w * h);
    for (var i = 0, j = 0; i < m.length; i++, j += 4) {
      var r = rgba[j], g = rgba[j + 1], b = rgba[j + 2];
      var mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      var s = mx ? 255 * (mx - mn) / mx : 0;
      m[i] = (mx > 95 && s < 70) ? 1 : 0;
    }
    return open(close(m, w, h, 13, 9), w, h, 7, 5);
  }

  function edgeMask(gray, w, h) {
    // vertical edges: Sobel in x, Otsu, then close wide so strokes join up
    var sx = new Float32Array(w * h), x, y;
    for (y = 1; y < h - 1; y++) {
      for (x = 1; x < w - 1; x++) {
        var i = y * w + x;
        sx[i] = Math.abs((gray[i - w + 1] + 2 * gray[i + 1] + gray[i + w + 1])
                       - (gray[i - w - 1] + 2 * gray[i - 1] + gray[i + w - 1]));
      }
    }
    var thr = otsu(histogram(sx, 1));
    var m = new Uint8Array(w * h);
    for (var k = 0; k < m.length; k++) m[k] = sx[k] > thr ? 1 : 0;
    m = close(m, w, h, 17, 5);
    m = close(m, w, h, 17, 5);
    return open(m, w, h, 5, 3);
  }
  /* --------------------------------------------------------------- warp */
  /* Straighten a rotated rectangle out of the photo by bilinear sampling. */
  function warpRect(rgba, w, h, rect, outW, minAspect, maxAspect) {
    var aspect = clamp(rect.rw / Math.max(1, rect.rh), minAspect || 1.8, maxAspect || 6.0);
    outW = Math.max(8, Math.round(outW));
    var outH = Math.max(4, Math.round(outW / aspect));
    var sx = rect.rw / outW, sy = rect.rh / outH;
    var cos = Math.cos(rect.angle), sin = Math.sin(rect.angle);
    var out = new Uint8ClampedArray(outW * outH * 4);
    var ox = (outW - 1) / 2, oy = (outH - 1) / 2;
    for (var y = 0; y < outH; y++) {
      var v = (y - oy) * sy;
      for (var x = 0; x < outW; x++) {
        var u = (x - ox) * sx;
        var sxp = rect.cx + u * cos - v * sin;
        var syp = rect.cy + u * sin + v * cos;
        var o = (y * outW + x) * 4;
        if (sxp < 0 || syp < 0 || sxp > w - 1 || syp > h - 1) { out[o + 3] = 255; continue; }
        var x0 = sxp | 0, y0 = syp | 0, x1 = Math.min(x0 + 1, w - 1), y1 = Math.min(y0 + 1, h - 1);
        var wx = sxp - x0, wy = syp - y0;
        var i00 = (y0 * w + x0) * 4, i01 = (y0 * w + x1) * 4;
        var i10 = (y1 * w + x0) * 4, i11 = (y1 * w + x1) * 4;
        for (var c = 0; c < 3; c++) {
          var top = rgba[i00 + c] * (1 - wx) + rgba[i01 + c] * wx;
          var bot = rgba[i10 + c] * (1 - wx) + rgba[i11 + c] * wx;
          out[o + c] = top * (1 - wy) + bot * wy;
        }
        out[o + 3] = 255;
      }
    }
    return { rgba: out, w: outW, h: outH, gray: toGray(out, outW, outH) };
  }

  /* ---------------------------------------------------------- detection */

  function bboxOf(rect) {
    var c = Math.abs(Math.cos(rect.angle)), s = Math.abs(Math.sin(rect.angle));
    var bw = rect.rw * c + rect.rh * s, bh = rect.rw * s + rect.rh * c;
    return { x: rect.cx - bw / 2, y: rect.cy - bh / 2, w: bw, h: bh };
  }

  function iou(a, b) {
    var A = bboxOf(a), B = bboxOf(b);
    var x0 = Math.max(A.x, B.x), y0 = Math.max(A.y, B.y);
    var x1 = Math.min(A.x + A.w, B.x + B.w), y1 = Math.min(A.y + A.h, B.y + B.h);
    if (x1 <= x0 || y1 <= y0) return 0;
    var inter = (x1 - x0) * (y1 - y0);
    return inter / (A.w * A.h + B.w * B.h - inter);
  }

  /* How many glyph-sized blobs sit inside this rectangle (Python's _text_score). */
  function textScore(gray, w, h, rect) {
    var bb = bboxOf(rect);
    var x0 = Math.max(0, Math.floor(bb.x)), y0 = Math.max(0, Math.floor(bb.y));
    var x1 = Math.min(w, Math.ceil(bb.x + bb.w)), y1 = Math.min(h, Math.ceil(bb.y + bb.h));
    var rw = x1 - x0, rh = y1 - y0;
    if (rw < 20 || rh < 8) return { score: 0, glyphs: 0 };
    var scale = 240 / rw, dh = Math.max(1, Math.round(rh * scale));
    var roi = new Float32Array(240 * dh);
    for (var y = 0; y < dh; y++) {
      var sy = Math.min(y1 - 1, y0 + Math.floor(y / scale));
      for (var x = 0; x < 240; x++) {
        var sx = Math.min(x1 - 1, x0 + Math.floor(x / scale));
        roi[y * 240 + x] = gray[sy * w + sx];
      }
    }
    var thr = otsu(histogram(roi, 1));
    var mask = new Uint8Array(240 * dh);
    for (var i = 0; i < roi.length; i++) mask[i] = roi[i] <= thr ? 1 : 0;
    var comps = components(mask, 240, dh, 12).stats;
    var good = 0;
    for (var k = 0; k < comps.length; k++) {
      var c = comps[k];
      if (c.h < 0.28 * dh || c.h > 0.95 * dh) continue;
      if (c.w > 0.30 * 240) continue;
      good++;
    }
    return { score: Math.min(good / 8, 1), glyphs: good };
  }

  function scoreCandidate(gray, w, h, rect) {
    var t = textScore(gray, w, h, rect);
    if (t.glyphs < 2) return -1;
    var aspect = rect.rw / Math.max(1, rect.rh);
    var prior = Math.exp(-0.5 * Math.pow((aspect - 3.3) / 1.3, 2));
    var bb = bboxOf(rect);
    var x0 = Math.max(0, Math.floor(bb.x)), y0 = Math.max(0, Math.floor(bb.y));
    var x1 = Math.min(w, Math.ceil(bb.x + bb.w)), y1 = Math.min(h, Math.ceil(bb.y + bb.h));
    var n = 0, sum = 0, sum2 = 0, white = 0;
    for (var y = y0; y < y1; y++) {
      for (var x = x0; x < x1; x++) {
        var v = gray[y * w + x];
        sum += v; sum2 += v * v; n++;
        if (v > 110) white++;
      }
    }
    if (!n) return -1;
    var mean = sum / n, std = Math.sqrt(Math.max(0, sum2 / n - mean * mean));
    var contrast = Math.min(1, std / 64);
    var whiteness = white / n;
    var size = Math.min(1, (bb.w * bb.h) / (0.25 * w * h));
    return 0.45 * t.score + 0.20 * prior + 0.15 * contrast + 0.12 * whiteness + 0.08 * size;
  }

  function findCandidates(rgba, gray, w, h, topK) {
    var imgArea = w * h, minArea = 0.0015 * imgArea;
    var white = whiteMask(rgba, w, h);
    var edges = edgeMask(gray, w, h);
    var all = components(white, w, h, minArea).stats.concat(components(edges, w, h, minArea).stats);
    var cands = [];
    for (var i = 0; i < all.length; i++) {
      var c = all[i];
      if (c.rw < 8 || c.rh < 8) continue;
      var aspect = c.rw / c.rh;
      if (aspect < MIN_ASPECT || aspect > MAX_ASPECT) continue;
      var rectArea = c.rw * c.rh;
      if (rectArea <= 0 || c.area / rectArea < 0.35) continue;
      var rect = { cx: c.cx, cy: c.cy, rw: c.rw, rh: c.rh, angle: c.angle };
      var score = scoreCandidate(gray, w, h, rect);
      if (score <= 0) continue;
      cands.push({ rect: rect, score: score });
    }
    cands.sort(function (a, b) { return b.score - a.score; });
    var kept = [];
    for (var k = 0; k < cands.length && kept.length < (topK || 3); k++) {
      var ok = true;
      for (var j = 0; j < kept.length; j++) if (iou(cands[k].rect, kept[j].rect) >= 0.4) { ok = false; break; }
      if (ok) kept.push(cands[k]);
    }
    return kept;
  }
  /* ------------------------------------------------------------- the CNN */

  function b64ToF32(b64) {
    var bin;
    if (typeof atob === 'function') {
      bin = atob(b64);
      var bytes = new Uint8Array(bin.length);
      for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      return new Float32Array(bytes.buffer, 0, bytes.length >> 2);
    }
    var buf = Buffer.from(b64, 'base64');
    return new Float32Array(buf.buffer, buf.byteOffset, buf.length >> 2);
  }

  function loadModel(json) {
    var digits = json.digits;
    var classes = json.classes.split('');
    var digitIdx = [], letterIdx = [];
    for (var i = 0; i < classes.length; i++) {
      if (digits.indexOf(classes[i]) >= 0) digitIdx.push(i); else letterIdx.push(i);
    }
    return {
      classes: classes, latin: json.latin, digits: digits,
      size: json.size || 24, margin: json.margin || 8,
      w1: b64ToF32(json.w1), b1: b64ToF32(json.b1),
      w2: b64ToF32(json.w2), b2: b64ToF32(json.b2),
      w3: b64ToF32(json.w3), b3: b64ToF32(json.b3),
      w4: b64ToF32(json.w4), b4: b64ToF32(json.b4),
      digitIdx: digitIdx, letterIdx: letterIdx
    };
  }

  function conv3x3(inp, inC, h, w, W, B, outC) {
    var out = new Float32Array(outC * h * w);
    for (var o = 0; o < outC; o++) {
      var wBase = o * inC * 9, ob = B[o], oBase = o * h * w;
      for (var y = 0; y < h; y++) {
        for (var x = 0; x < w; x++) {
          var sum = ob;
          for (var c = 0; c < inC; c++) {
            var cBase = c * h * w, kBase = wBase + c * 9;
            for (var dy = -1; dy <= 1; dy++) {
              var yy = y + dy;
              if (yy < 0 || yy >= h) continue;
              for (var dx = -1; dx <= 1; dx++) {
                var xx = x + dx;
                if (xx < 0 || xx >= w) continue;
                sum += inp[cBase + yy * w + xx] * W[kBase + (dy + 1) * 3 + (dx + 1)];
              }
            }
          }
          out[oBase + y * w + x] = sum > 0 ? sum : 0;
        }
      }
    }
    return out;
  }

  function maxpool2(inp, c, h, w) {
    var h2 = h >> 1, w2 = w >> 1, out = new Float32Array(c * h2 * w2);
    for (var ch = 0; ch < c; ch++) {
      for (var y = 0; y < h2; y++) {
        for (var x = 0; x < w2; x++) {
          var i = ch * h * w + (y * 2) * w + x * 2;
          var m = inp[i];
          if (inp[i + 1] > m) m = inp[i + 1];
          if (inp[i + w] > m) m = inp[i + w];
          if (inp[i + w + 1] > m) m = inp[i + w + 1];
          out[ch * h2 * w2 + y * w2 + x] = m;
        }
      }
    }
    return { data: out, h: h2, w: w2 };
  }

  function fitGlyph(mask, gw, gh, size, margin) {
    size = size || 24; margin = margin || 8;
    var out = new Float32Array(size * size);
    if (gw < 1 || gh < 1) return out;
    var s = Math.min((size - margin) / gh, (size - margin) / gw);
    var nw = Math.max(1, Math.round(gw * s)), nh = Math.max(1, Math.round(gh * s));
    var ox = Math.floor((size - nw) / 2), oy = Math.floor((size - nh) / 2);
    for (var y = 0; y < nh; y++) {
      var sy = Math.min(gh - 1, Math.max(0, (y + 0.5) * gh / nh - 0.5));
      var y0 = Math.floor(sy), y1 = Math.min(y0 + 1, gh - 1), wy = sy - y0;
      for (var x = 0; x < nw; x++) {
        var sx = Math.min(gw - 1, Math.max(0, (x + 0.5) * gw / nw - 0.5));
        var x0 = Math.floor(sx), x1 = Math.min(x0 + 1, gw - 1), wx = sx - x0;
        var top = mask[y0 * gw + x0] * (1 - wx) + mask[y0 * gw + x1] * wx;
        var bot = mask[y1 * gw + x0] * (1 - wx) + mask[y1 * gw + x1] * wx;
        out[(oy + y) * size + ox + x] = top * (1 - wy) + bot * wy;
      }
    }
    return out;
  }

  function classifyGlyph(model, mask, gw, gh) {
    var size = model.size;
    var x = fitGlyph(mask, gw, gh, size, model.margin);
    var c1 = conv3x3(x, 1, size, size, model.w1, model.b1, 8);
    var p1 = maxpool2(c1, 8, size, size);
    var c2 = conv3x3(p1.data, 8, p1.h, p1.w, model.w2, model.b2, 12);
    var p2 = maxpool2(c2, 12, p1.h, p1.w);
    var flat = p2.data, n = flat.length, i, o;
    var h3 = new Float32Array(32);
    for (o = 0; o < 32; o++) {
      var sum = model.b3[o];
      for (i = 0; i < n; i++) sum += flat[i] * model.w3[i * 32 + o];
      h3[o] = sum > 0 ? sum : 0;
    }
    var logits = new Float32Array(model.classes.length);
    for (o = 0; o < logits.length; o++) {
      var s2 = model.b4[o];
      for (i = 0; i < 32; i++) s2 += h3[i] * model.w4[i * logits.length + o];
      logits[o] = s2;
    }
    var mx = -Infinity;
    for (i = 0; i < logits.length; i++) if (logits[i] > mx) mx = logits[i];
    var tot = 0;
    for (i = 0; i < logits.length; i++) { logits[i] = Math.exp(logits[i] - mx); tot += logits[i]; }
    for (i = 0; i < logits.length; i++) logits[i] /= tot;

    var di = model.digitIdx[0], li = model.letterIdx[0], best = 0;
    for (i = 0; i < model.digitIdx.length; i++) if (logits[model.digitIdx[i]] > logits[di]) di = model.digitIdx[i];
    for (i = 0; i < model.letterIdx.length; i++) if (logits[model.letterIdx[i]] > logits[li]) li = model.letterIdx[i];
    for (i = 0; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
    var cls = model.classes[best];
    var isDigit = model.digits.indexOf(cls) >= 0;
    return {
      char: cls, latin: model.latin[cls] || '', type: isDigit ? 'digit' : 'letter',
      score: logits[best],
      digitChar: model.classes[di], digitLatin: model.latin[model.classes[di]] || '',
      digitScore: logits[di],
      letterChar: model.classes[li], letterScore: logits[li]
    };
  }
  /* -------------------------------------------------------- segmentation */

  var _medWin = new Float32Array(9);

  function median3(g, w, h) {
    // 3x3 median with an insertion sort into a reused buffer: no allocation per pixel.
    var out = new Float32Array(w * h), win = _medWin;
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        var n = 0, i, v;
        for (var dy = -1; dy <= 1; dy++) {
          var yy = y + dy;
          if (yy < 0 || yy >= h) continue;
          var row = yy * w;
          for (var dx = -1; dx <= 1; dx++) {
            var xx = x + dx;
            if (xx < 0 || xx >= w) continue;
            v = g[row + xx];
            for (i = n; i > 0 && win[i - 1] > v; i--) win[i] = win[i - 1];
            win[i] = v;
            n++;
          }
        }
        out[y * w + x] = win[n >> 1];
      }
    }
    return out;
  }

  function medianOf(list) {
    if (!list.length) return 0;
    var a = list.slice().sort(function (x, y) { return x - y; });
    var m = a.length >> 1;
    return a.length % 2 ? a[m] : 0.5 * (a[m - 1] + a[m]);
  }

  function cropMask(labels, comp) {
    var data = new Float32Array(comp.w * comp.h);
    for (var y = 0; y < comp.h; y++) {
      for (var x = 0; x < comp.w; x++) {
        data[y * comp.w + x] = labels[(comp.y + y) * comp._W + (comp.x + x)] === comp.label ? 1 : 0;
      }
    }
    return { data: data, w: comp.w, h: comp.h };
  }

  function valleys(col, minGap) {
    var cand = [];
    for (var x = 1; x < col.length - 1; x++) {
      if (col[x] <= col[x - 1] && col[x] <= col[x + 1]) cand.push([col[x], x]);
    }
    cand.sort(function (a, b) { return a[0] - b[0]; });
    var picked = [];
    for (var i = 0; i < cand.length; i++) {
      var ok = true;
      for (var j = 0; j < picked.length; j++) if (Math.abs(cand[i][1] - picked[j]) < minGap) { ok = false; break; }
      if (ok) picked.push(cand[i][1]);
    }
    return picked.sort(function (a, b) { return a - b; });
  }

  function splitBlob(blob, medW) {
    var w = blob.w, h = blob.h;
    if (medW <= 0 || w < 1.45 * medW) return [blob];
    var k = Math.round(w / medW);
    if (k < 2) return [blob];
    var col = new Float64Array(w);
    for (var x = 0; x < w; x++) {
      var s = 0;
      for (var y = 0; y < h; y++) s += blob.data[y * w + x];
      col[x] = s;
    }
    var smooth = new Float64Array(w);
    for (x = 0; x < w; x++) {
      var a = col[Math.max(0, x - 1)], b = col[x], c = col[Math.min(w - 1, x + 1)];
      smooth[x] = (a + b + c) / 3;
    }
    var cuts = valleys(smooth, Math.max(3, Math.round(0.55 * medW))).slice(0, k - 1);
    if (!cuts.length) return [blob];
    cuts.sort(function (p, q) { return p - q; });
    var pieces = [], prev = 0;
    for (var i = 0; i < cuts.length; i++) {
      pieces.push({ data: blob.data, w: cuts[i] - prev, h: h, xoff: prev });
      prev = cuts[i];
    }
    pieces.push({ data: blob.data, w: w - prev, h: h, xoff: prev });
    pieces = pieces.filter(function (p) { return p.w >= 3; });
    if (pieces.length < 2) return [blob];
    var minW = Math.min.apply(null, pieces.map(function (p) { return p.w; }));
    if (minW < 0.35 * medW) return [blob];
    return pieces;
  }

  function pieceMask(blob, piece) {
    var data = new Float32Array(piece.w * piece.h);
    for (var y = 0; y < piece.h; y++) {
      for (var x = 0; x < piece.w; x++) data[y * piece.w + x] = blob.data[y * blob.w + piece.xoff + x];
    }
    return { data: data, w: piece.w, h: piece.h };
  }

  function clusterRows(comps) {
    comps.sort(function (a, b) { return a.y - b.y; });
    var rows = [];
    for (var i = 0; i < comps.length; i++) {
      var c = comps[i], placed = false;
      for (var r = 0; r < rows.length; r++) {
        var y0 = Infinity, y1 = -Infinity;
        for (var j = 0; j < rows[r].length; j++) {
          y0 = Math.min(y0, rows[r][j].y);
          y1 = Math.max(y1, rows[r][j].y + rows[r][j].h);
        }
        var overlap = Math.min(y1, c.y + c.h) - Math.max(y0, c.y);
        if (overlap > 0.55 * Math.min(c.h, y1 - y0)) { rows[r].push(c); placed = true; break; }
      }
      if (!placed) rows.push([c]);
    }
    return rows;
  }

  function groupRow(glyphs, rowW) {
    var gaps = [];
    for (var i = 0; i < glyphs.length - 1; i++) {
      gaps.push(glyphs[i + 1].x - (glyphs[i].x + glyphs[i].w));
    }
    if (!gaps.length) return [glyphs];
    var thr = Math.max(2.2 * medianOf(gaps), 0.02 * rowW);
    var groups = [], cur = [glyphs[0]];
    for (var k = 0; k < gaps.length; k++) {
      if (gaps[k] > thr) { groups.push(cur); cur = [glyphs[k + 1]]; }
      else cur.push(glyphs[k + 1]);
    }
    groups.push(cur);
    return groups;
  }

  function segmentPlate(plate) {
    // Python upscales the 480 px warp by two; a full-resolution crop does not
    // need it, so only small plates are scaled up.
    var k = plate.w < 700 ? 2 : 1;
    var W = plate.w * k, H = plate.h * k;
    var g = k > 1 ? resizeGray(plate.gray, plate.w, plate.h, W, H) : plate.gray;
    g = grayClahe(g, W, H);
    g = median3(g, W, H);
    var thr = otsu(histogram(g, 1));
    var mask = new Uint8Array(W * H), ink = 0, i;
    for (i = 0; i < g.length; i++) { mask[i] = g[i] <= thr ? 1 : 0; if (mask[i]) ink++; }
    if (ink / (W * H) > 0.55) { for (i = 0; i < mask.length; i++) mask[i] = mask[i] ? 0 : 1; }
    mask = close(mask, W, H, 3, 3);
    var m = Math.max(2, Math.round(0.03 * Math.min(H, W)));
    for (var y = 0; y < H; y++) {
      for (var x = 0; x < W; x++) {
        if (x < m || y < m || x >= W - m || y >= H - m) mask[y * W + x] = 0;
      }
    }
    var found = components(mask, W, H, 25);
    var labels = found.labels, comps = [];
    for (i = 0; i < found.stats.length; i++) {
      var c = found.stats[i];
      if (c.h < 0.12 * H) continue;
      if (c.w > 0.55 * W || c.h > 0.95 * H) continue;
      c._W = W;
      comps.push(c);
    }
    var rows = [];
    var rawRows = clusterRows(comps);
    for (var r = 0; r < rawRows.length; r++) {
      var rowComps = rawRows[r];
      var maxH = 0;
      for (i = 0; i < rowComps.length; i++) maxH = Math.max(maxH, rowComps[i].h);
      var keep = rowComps.filter(function (c) { return c.h >= 0.55 * maxH; });
      if (keep.length < 2) continue;
      var widths = keep.map(function (c) { return c.w; });
      var medAll = medianOf(widths);
      var narrow = widths.filter(function (v) { return v <= medAll; });
      var medW = narrow.length ? medianOf(narrow) : medAll;
      var glyphs = [];
      for (i = 0; i < keep.length; i++) {
        var blob = cropMask(labels, keep[i]);
        var pieces = splitBlob(blob, medW);
        var offset = 0;
        for (var p = 0; p < pieces.length; p++) {
          var piece = pieces[p];
          var maskP = piece.xoff !== undefined ? pieceMask(blob, piece) : piece;
          glyphs.push({ mask: maskP.data, w: maskP.w, h: maskP.h,
                        x: keep[i].x + offset, y: keep[i].y });
          offset += maskP.w;
        }
      }
      glyphs.sort(function (a, b) { return a.x - b.x; });
      rows.push({ glyphs: glyphs, groups: groupRow(glyphs, W) });
    }
    return { rows: rows, binary: mask, gray: g, w: W, h: H };
  }

  function bestWindow(group, maxLen) {
    var best = null, bestKey = -1e9;
    for (var i = 0; i + maxLen <= group.length; i++) {
      var w = group.slice(i, i + maxLen);
      var key = w.reduce(function (a, g) { return a + g.digitScore; }, 0);
      if (key > bestKey) { bestKey = key; best = w; }
    }
    return best || group;
  }

  /* The number block: 3 to 6 glyphs that read as digits, evenly spaced. */
  function pickNumber(rows, minDigits, maxDigits, minMeanScore) {
    minDigits = minDigits || 3; maxDigits = maxDigits || 6;
    minMeanScore = minMeanScore || 0.35;
    var best = null;
    for (var r = 0; r < rows.length; r++) {
      for (var gi = 0; gi < rows[r].groups.length; gi++) {
        var group = rows[r].groups[gi];
        var cand = group.length <= maxDigits ? group : bestWindow(group, maxDigits);
        if (cand.length < minDigits) continue;
        var sum = 0, edge = 0, ws = [], hs = [];
        for (var i = 0; i < cand.length; i++) {
          sum += cand[i].digitScore;
          edge += cand[i].digitScore - cand[i].letterScore;
          ws.push(cand[i].w); hs.push(cand[i].h);
        }
        var mean = sum / cand.length;
        if (mean < minMeanScore) continue;
        var wm = ws.reduce(function (a, b) { return a + b; }, 0) / ws.length;
        var hm = hs.reduce(function (a, b) { return a + b; }, 0) / hs.length;
        var wcv = Math.sqrt(ws.reduce(function (a, b) { return a + (b - wm) * (b - wm); }, 0) / ws.length) / (wm + 1e-6);
        var hcv = Math.sqrt(hs.reduce(function (a, b) { return a + (b - hm) * (b - hm); }, 0) / hs.length) / (hm + 1e-6);
        var key = edge + 0.30 * cand.length * (1 - Math.min(1, wcv)) + 0.20 * cand.length * (1 - Math.min(1, hcv));
        if (!best || key > best.key) best = { key: key, glyphs: cand, meanDigitScore: mean };
      }
    }
    if (!best) return null;
    best.textLatin = best.glyphs.map(function (g) { return g.digitLatin; }).join('');
    best.textArabic = best.glyphs.map(function (g) { return g.digitChar; }).join('');
    best.minScore = Math.min.apply(null, best.glyphs.map(function (g) { return g.digitScore; }));
    return best;
  }
  /* ------------------------------------------------------------- reading */

  function now() {
    return (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
  }

  function classifyGlyphs(model, seg) {
    for (var r = 0; r < seg.rows.length; r++) {
      var glyphs = seg.rows[r].glyphs;
      for (var i = 0; i < glyphs.length; i++) {
        var res = classifyGlyph(model, glyphs[i].mask, glyphs[i].w, glyphs[i].h);
        for (var k in res) if (Object.prototype.hasOwnProperty.call(res, k)) glyphs[i][k] = res[k];
      }
    }
    return seg;
  }

  function scaleRect(rect, k) {
    return { cx: rect.cx * k, cy: rect.cy * k, rw: rect.rw * k, rh: rect.rh * k, angle: rect.angle };
  }

  function cropRGBA(rgba, w, h, x0, y0, cw, ch) {
    var out = new Uint8ClampedArray(cw * ch * 4);
    for (var y = 0; y < ch; y++) {
      var sy = y0 + y;
      if (sy < 0 || sy >= h) continue;
      for (var x = 0; x < cw; x++) {
        var sx = x0 + x;
        if (sx < 0 || sx >= w) continue;
        var i = (sy * w + sx) * 4, o = (y * cw + x) * 4;
        out[o] = rgba[i]; out[o + 1] = rgba[i + 1]; out[o + 2] = rgba[i + 2]; out[o + 3] = 255;
      }
    }
    return out;
  }

  /* Tighten the detected box on the full-resolution photo, inside a crop. */
  function refineRect(rgba, w, h, rect) {
    var bb = bboxOf(rect);
    var padX = 0.18 * bb.w, padY = 0.25 * bb.h;
    var x0 = Math.max(0, Math.floor(bb.x - padX)), y0 = Math.max(0, Math.floor(bb.y - padY));
    var x1 = Math.min(w, Math.ceil(bb.x + bb.w + padX)), y1 = Math.min(h, Math.ceil(bb.y + bb.h + padY));
    var cw = x1 - x0, ch = y1 - y0;
    if (cw < 40 || ch < 16) return rect;
    var crop = cropRGBA(rgba, w, h, x0, y0, cw, ch);
    var mask = whiteMask(crop, cw, ch);
    var comps = components(mask, cw, ch, Math.max(200, 0.02 * cw * ch)).stats;
    var wantArea = 0.785 * rect.rw * rect.rh, best = null, bestD = Infinity;
    for (var i = 0; i < comps.length; i++) {
      var c = comps[i];
      var aspect = c.rw / Math.max(1, c.rh);
      if (aspect < 1.4 || aspect > 8.5) continue;
      var ratio = c.area / wantArea;
      if (ratio < 0.45 || ratio > 1.9) continue;
      var d = Math.abs(Math.log(ratio));
      if (d < bestD) { bestD = d; best = c; }
    }
    if (!best) return rect;
    return { cx: best.cx + x0, cy: best.cy + y0, rw: best.rw, rh: best.rh, angle: best.angle };
  }

  function readPlate(rgba, w, h, model, opts) {
    opts = opts || {};
    var t0 = now(), t;
    var maxSide = Math.max(w, h);
    var scale = Math.min(1, WORK_SIDE / maxSide);
    var ww = Math.max(32, Math.round(w * scale)), wh = Math.max(32, Math.round(h * scale));
    var workRgba = scale < 1 ? resizeRGBA(rgba, w, h, ww, wh) : rgba;
    var workGray = grayClahe(toGray(workRgba, ww, wh), ww, wh);
    var cands = findCandidates(workRgba, workGray, ww, wh, 3);
    t = now() - t0;
    if (!cands.length) return { found: false, stage: 'detection', timing: { detect: t } };

    var trials = [];
    for (var i = 0; i < cands.length; i++) {
      var plate = warpRect(workRgba, ww, wh, cands[i].rect, 480);
      var seg = classifyGlyphs(model, segmentPlate(plate));
      var read = pickNumber(seg.rows);
      trials.push({ cand: cands[i], plate: plate, seg: seg, read: read,
                    key: (read ? read.key : 0) + 0.1 * cands[i].score });
    }
    var best = trials[0];
    for (i = 1; i < trials.length; i++) if (trials[i].key > best.key) best = trials[i];

    // Full-resolution pass: same plate, cropped and read at the photo's own size.
    var nativeRect = refineRect(rgba, w, h, scaleRect(best.cand.rect, 1 / scale));
    var outW = clamp(Math.round(nativeRect.rw), 480, 1400);
    var plateN = warpRect(rgba, w, h, nativeRect, outW);
    var segN = classifyGlyphs(model, segmentPlate(plateN));
    var readN = pickNumber(segN.rows);

    return {
      found: true,
      rect: nativeRect,
      candidates: cands.length,
      detectScore: best.cand.score,
      plate: plateN,            // full-resolution straightened plate
      seg: segN,
      read: readN || best.read,
      readAtWorkSize: best.read,
      timing: { detect: t, total: now() - t0 }
    };
  }

  /* ------------------------------------------------------- his own list */

  var AR = '٠١٢٣٤٥٦٧٨٩', LAT = '0123456789';

  function normaliseDigits(text) {
    var out = '';
    for (var i = 0; i < String(text).length; i++) {
      var ch = String(text)[i], j = AR.indexOf(ch);
      if (j >= 0) out += LAT[j];
      else if (LAT.indexOf(ch) >= 0) out += ch;
    }
    return out;
  }

  function editDistance(a, b) {
    if (a === b) return 0;
    var prev = [], i, j;
    for (j = 0; j <= b.length; j++) prev[j] = j;
    for (i = 1; i <= a.length; i++) {
      var cur = [i];
      for (j = 1; j <= b.length; j++) {
        cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      }
      prev = cur;
    }
    return prev[b.length];
  }

  /* list: array of strings, or of {plate, note}. */
  function matchList(digits, list, maxDistance) {
    maxDistance = maxDistance === undefined ? 1 : maxDistance;
    var entries = (list || []).map(function (item) {
      if (typeof item === 'string') return { plate: item, digits: normaliseDigits(item), note: '' };
      return { plate: item.plate, digits: normaliseDigits(item.plate), note: item.note || '' };
    }).filter(function (e) { return e.digits.length; });
    var read = normaliseDigits(digits || '');
    if (!entries.length) return { state: 'no_list', size: 0, matches: [], near: [] };
    if (!read) return { state: 'no_read', size: entries.length, matches: [], near: [] };
    var exact = entries.filter(function (e) { return e.digits === read; });
    if (exact.length) return { state: 'in_list', size: entries.length, matches: exact, near: [] };
    var near = [];
    for (var i = 0; i < entries.length; i++) {
      var d = editDistance(read, entries[i].digits);
      if (d <= maxDistance) near.push({ plate: entries[i].plate, digits: entries[i].digits, note: entries[i].note, distance: d });
    }
    near.sort(function (a, b) { return a.distance - b.distance; });
    return { state: near.length ? 'close' : 'not_in_list', size: entries.length, matches: [], near: near.slice(0, 3) };
  }

  return {
    loadModel: loadModel,
    readPlate: readPlate,
    matchList: matchList,
    normaliseDigits: normaliseDigits,
    editDistance: editDistance,
    _internal: {
      toGray: toGray, resizeGray: resizeGray, resizeRGBA: resizeRGBA, otsu: otsu,
      histogram: histogram, close: close, open: open, dilate: dilate, erode: erode,
      clamp: clamp, components: components, whiteMask: whiteMask, edgeMask: edgeMask,
      grayClahe: grayClahe, warpRect: warpRect, findCandidates: findCandidates,
      segmentPlate: segmentPlate, classifyGlyphs: classifyGlyphs, classifyGlyph: classifyGlyph,
      pickNumber: pickNumber, fitGlyph: fitGlyph, bboxOf: bboxOf, textScore: textScore
    }
  };
});
