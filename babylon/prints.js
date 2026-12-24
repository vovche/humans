/**
 * Artwork for clothes and bags, drawn on a canvas so that any colour and any text works without image files.
 * Add a print: one function that draws inside 512 x 512 on a transparent canvas; a = main colour, b = second colour.
 * Keep the art original: no logos, no characters from films, games or anime.
 */
const S = 512;
const FONT = '"Arial Black", "Rubik", "Segoe UI Black", Impact, system-ui, sans-serif';

function text(x, s, cx, cy, size, fill, stroke, width = 440) {
  x.textAlign = 'center';
  x.textBaseline = 'middle';
  x.lineJoin = 'round';
  x.font = `900 ${size}px ${FONT}`;
  const w = x.measureText(s).width;
  x.save();
  x.translate(cx, cy);
  if (w > width) x.scale(width / w, Math.max(width / w, 0.6));
  if (stroke) {
    x.strokeStyle = stroke;
    x.lineWidth = size * 0.16;
    x.strokeText(s, 0, 0);
  }
  x.fillStyle = fill;
  x.fillText(s, 0, 0);
  x.restore();
}
function poly(x, pts, fill, stroke, w = 14) {
  x.beginPath();
  pts.forEach(([a, b], i) => (i ? x.lineTo(a, b) : x.moveTo(a, b)));
  x.closePath();
  if (fill) ((x.fillStyle = fill), x.fill());
  if (stroke) ((x.strokeStyle = stroke), (x.lineWidth = w), (x.lineJoin = 'round'), x.stroke());
}
function ellipse(x, cx, cy, rx, ry, fill, rot = 0) {
  x.beginPath();
  x.ellipse(cx, cy, rx, ry, rot, 0, 7);
  x.fillStyle = fill;
  x.fill();
}
const star = (cx, cy, R, r, n = 5, a0 = -Math.PI / 2) =>
  Array.from({ length: n * 2 }, (_, i) => {
    const q = a0 + (i * Math.PI) / n,
      l = i % 2 ? r : R;
    return [cx + Math.cos(q) * l, cy + Math.sin(q) * l];
  });
function pixels(x, rows, size, colours) {
  const ox = (S - rows[0].length * size) / 2,
    oy = (S - rows.length * size) / 2;
  rows.forEach((r, j) =>
    [...r].forEach((c, i) => {
      if (!colours[c]) return;
      x.fillStyle = colours[c];
      x.fillRect(ox + i * size, oy + j * size, size + 0.5, size + 0.5);
    }),
  );
}

export const PRINTS = {
  67(x, a, b) {
    x.save();
    x.translate(256, 256);
    x.rotate(-0.08);
    text(x, '6', -100, 22, 330, a, b, 230);
    text(x, '7', 104, -22, 330, a, b, 230);
    x.restore();
    for (const [cx, up] of [
      [60, 1],
      [452, 0],
    ]) {
      const y = up ? 92 : 420,
        d = up ? -1 : 1;
      poly(
        x,
        [
          [cx - 36, y],
          [cx, y + 46 * d],
          [cx + 36, y],
        ],
        b,
      );
    }
  },
  hero67(x, a, b) {
    poly(x, star(256, 256, 250, 196, 12), b);
    ellipse(x, 256, 256, 176, 176, a);
    text(x, '67', 256, 268, 200, b, null, 290);
  },
  comet(x, a, b) {
    const hex = Array.from({ length: 6 }, (_, i) => [
      256 + Math.cos((i * Math.PI) / 3) * 236,
      256 + Math.sin((i * Math.PI) / 3) * 236,
    ]);
    poly(x, hex, b, a, 22);
    for (const [dy, l] of [
      [-52, 190],
      [0, 250],
      [52, 170],
    ])
      poly(
        x,
        [
          [330 - l, 330 + dy * 0.6 + l * 0.35],
          [330, 176 + dy + 12],
          [338, 176 + dy + 46],
        ],
        a,
      );
    poly(x, star(330, 200, 104, 48, 5, -0.5), a, b, 10);
  },
  npc(x, a, b) {
    x.fillStyle = b;
    x.fillRect(24, 120, 464, 236);
    x.fillStyle = a;
    x.fillRect(40, 136, 432, 204);
    text(x, 'NPC', 256, 246, 170, b, null, 380);
    poly(
      x,
      [
        [216, 356],
        [296, 356],
        [256, 412],
      ],
      b,
    );
  },
  404(x, a, b) {
    text(x, '404', 256, 206, 230, a, b, 440);
    text(x, 'OUTFIT NOT FOUND', 256, 366, 58, a, null, 440);
  },
  afk(x, a, b) {
    text(x, 'AFK', 256, 210, 220, a, b, 430);
    text(x, 'be right back (no)', 256, 360, 54, a, null, 420);
  },
  gg(x, a, b) {
    x.save();
    x.translate(256, 256);
    x.transform(1, 0, -0.18, 1, 0, 0);
    text(x, 'GG', 14, 14, 330, b, null, 440);
    text(x, 'GG', 0, 0, 330, a, null, 440);
    x.restore();
  },
  cat(x, a, b) {
    const rows = [
      '.b.........b.',
      'bab.......bab',
      'baab.....baab',
      'baaabbbbbaaab',
      'baaaaaaaaaaab',
      'baabbaaabbaab',
      'baabbaaabbaab',
      'baaaaabaaaaab',
      'baaabababaaab',
      'baaaababaaaab',
      '.baaaaaaaaab.',
      '..bbbbbbbbb..',
    ];
    pixels(x, rows, 34, { a, b });
  },
  capy(x, a, b) {
    for (const s of [-1, 1]) ellipse(x, 256 + s * 128, 122, 40, 34, b);
    x.beginPath();
    x.roundRect(86, 108, 340, 316, 130);
    x.fillStyle = a;
    x.fill();
    x.beginPath();
    x.roundRect(146, 270, 220, 148, 66);
    x.fillStyle = b;
    x.fill();
    for (const s of [-1, 1]) {
      ellipse(x, 256 + s * 110, 218, 32, 9, b); // sleepy eyes
      ellipse(x, 256 + s * 46, 314, 15, 20, a);
    }
    ellipse(x, 256, 82, 46, 40, '#f08a24'); // tangerine on the head
    ellipse(x, 280, 40, 26, 11, '#4f8f3a', -0.5);
  },
  ramen(x, a, b) {
    for (const i of [0, 1, 2]) {
      x.beginPath();
      x.moveTo(176 + i * 80, 190);
      x.bezierCurveTo(130 + i * 80, 140, 222 + i * 80, 110, 176 + i * 80, 50);
      x.strokeStyle = b;
      x.lineWidth = 18;
      x.lineCap = 'round';
      x.stroke();
    }
    x.beginPath();
    x.arc(256, 238, 210, 0, Math.PI);
    x.closePath();
    x.fillStyle = a;
    x.fill();
    ellipse(x, 256, 238, 210, 44, b);
    ellipse(x, 256, 240, 180, 30, '#f2c14e');
    ellipse(x, 330, 232, 44, 20, '#fff6e6');
    ellipse(x, 330, 232, 18, 9, '#f08a24');
    x.fillStyle = a;
    x.fillRect(186, 430, 140, 34);
  },
};

export const PATTERNS = {
  stripes(x, b) {
    x.fillStyle = b;
    for (let i = 0; i < 4; i++) x.fillRect(0, i * 128, S, 56);
  },
  checks(x, b) {
    x.fillStyle = b;
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if ((i + j) % 2) x.fillRect(i * 128, j * 128, 128, 128);
  },
  dots(x, b) {
    for (let i = 0; i < 4; i++)
      for (let j = 0; j < 4; j++) ellipse(x, 32 + i * 128 + (j % 2) * 64, 64 + j * 128, 26, 26, b);
  },
  stars(x, b) {
    for (const [i, j, r] of [
      [110, 120, 78],
      [360, 90, 46],
      [250, 290, 58],
      [420, 360, 82],
      [100, 410, 50],
    ])
      poly(x, star(i, j, r, r * 0.44), b);
  },
  hearts(x, b) {
    x.fillStyle = b;
    for (const [i, j, r] of [
      [120, 110, 1],
      [376, 366, 1],
      [376, 110, 0.6],
      [120, 366, 0.6],
    ]) {
      x.save();
      x.translate(i, j);
      x.scale(r, r);
      x.beginPath();
      x.moveTo(0, 62);
      x.bezierCurveTo(-110, -10, -60, -90, 0, -34);
      x.bezierCurveTo(60, -90, 110, -10, 0, 62);
      x.fill();
      x.restore();
    }
  },
  /** Pixel camouflage in the manner of the Ukrainian MM-14. Fixed four-colour palette, tiles seamlessly; colours are ignored. */
  mm14(x) {
    const N = 64,
      C = S / N,
      cell = Array.from({ length: N }, () => Array(N).fill(0));
    let seed = 1414;
    const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296,
      at = (a, b) => ((a % N) + N) % N;
    for (const [c, n, len] of [
      [2, 46, 8],
      [1, 60, 7],
      [3, 54, 3],
    ])
      for (let i = 0; i < n; i++) {
        let a = Math.floor(rnd() * N),
          b = Math.floor(rnd() * N);
        for (let k = 0, m = 3 + Math.floor(rnd() * len); k < m; k++) {
          const w = rnd() < 0.5 ? 2 : 1,
            h = w === 2 ? (rnd() < 0.5 ? 2 : 1) : 2;
          for (let p = 0; p < w; p++) for (let q = 0; q < h; q++) cell[at(a + p)][at(b + q)] = c;
          if (rnd() < 0.5) a += rnd() < 0.5 ? 2 : -2;
          else b += rnd() < 0.5 ? 2 : -2;
        }
      }
    const palette = ['#a9a07c', '#6d774a', '#6b5840', '#3a3f2e'];
    for (let i = 0; i < N; i++)
      for (let j = 0; j < N; j++) {
        x.fillStyle = palette[cell[i][j]];
        x.fillRect(i * C, j * C, C + 0.5, C + 0.5);
      }
  },
  waves(x, b) {
    x.strokeStyle = b;
    x.lineWidth = 9;
    const r = 64;
    for (let j = 9; j >= -1; j--)
      for (let i = -1; i < 6; i++) {
        const cx = i * 128 + (j % 2 ? 64 : 0),
          cy = j * 64 + 64;
        x.save();
        x.beginPath();
        x.arc(cx, cy, r, Math.PI, 0);
        x.lineTo(cx + r, cy);
        x.clip();
        for (const q of [60, 40, 20]) {
          x.beginPath();
          x.arc(cx, cy, q, Math.PI, 0);
          x.stroke();
        }
        x.restore();
      }
  },
  camo(x, b) {
    let s = 7;
    const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
    for (let n = 0; n < 26; n++) {
      const cx = rnd() * S,
        cy = rnd() * S,
        rx = 34 + rnd() * 52,
        ry = 20 + rnd() * 30,
        q = rnd() * 3;
      x.globalAlpha = n % 3 ? 1 : 0.5;
      for (const dx of [-S, 0, S]) for (const dy of [-S, 0, S]) ellipse(x, cx + dx, cy + dy, rx, ry, b, q);
    }
    x.globalAlpha = 1;
  },
};

/** Colours used when a print gives none */
const COLOURS = { capy: ['#c98a55', '#5b3a22'], ramen: ['#c33a2a', '#1b1b22'] };
/** print: '67' | { id?, text?, color?, color2? } */
export function drawPrint(x, print) {
  const p = typeof print === 'string' ? { id: print } : print,
    own = (!p.text && COLOURS[p.id]) || ['#ffffff', '#1b1b22'],
    a = p.color ?? own[0],
    b = p.color2 ?? own[1];
  x.save();
  x.clearRect(0, 0, S, S);
  if (p.text) {
    const lines = String(p.text)
        .slice(0, 60)
        .split(p.text.length > 7 ? /\s+/ : '\n')
        .slice(0, 4),
      size = Math.min(260, 400 / lines.length);
    lines.forEach((l, i) => text(x, l, 256, 256 + (i - (lines.length - 1) / 2) * size * 1.05, size, a, b, 450));
  } else if (PRINTS[p.id]) PRINTS[p.id](x, a, b);
  else throw new Error(`Unknown print "${p.id}". Available: ${Object.keys(PRINTS).join(', ')}`);
  x.restore();
}
export function drawPattern(x, id, color, color2) {
  if (!PATTERNS[id]) throw new Error(`Unknown pattern "${id}". Available: ${Object.keys(PATTERNS).join(', ')}`);
  x.save();
  x.fillStyle = color;
  x.fillRect(0, 0, S, S);
  PATTERNS[id](x, color2);
  x.restore();
}
