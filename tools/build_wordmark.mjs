/**
 * Build a self-contained SVG for Markdown renderers that isolate image files.
 *
 * Run `node tools/build_wordmark.mjs` from any directory. Only the vector
 * overlay moves. The original letterforms and alpha channel stay untouched.
 * No external fonts, scripts, requests or runtime dependencies are needed.
 */
import { readFileSync, writeFileSync } from "node:fs";

const asset = name => new URL("../docs/assets/" + name, import.meta.url);
const original = readFileSync(asset("coai-wordmark.png"));
if (original.readUInt32BE(16) !== 2172 || original.readUInt32BE(20) !== 724) {
  throw new Error("Realign the star anchors before changing the canvas.");
}

// Coordinates follow highlights already present in the four letter strokes.
// Different periods keep the stars from flashing as a single group.
const anchors = [
  [120, 251, 15], [215, 208, 23], [296, 163, 49], [352, 98, 14],
  [554, 112, 18], [88, 441, 15], [358, 581, 25], [475, 560, 17],
  [701, 434, 25], [957, 331, 14], [989, 584, 42], [894, 648, 17],
  [1147, 215, 40], [1261, 465, 18], [1433, 157, 16], [1571, 193, 43],
  [1592, 305, 20], [1706, 430, 24], [1894, 98, 18], [2015, 243, 48],
  [1913, 325, 21], [1981, 543, 28], [1908, 640, 16],
];
const glints = anchors.map(([x, y, r], i) => {
  const duration = (2.8 + (i * 7 % 13) / 5).toFixed(1);
  const delay = (-i * 0.71).toFixed(2);
  return `  <g transform="translate(${x} ${y}) scale(${r / 40})">
    <use xlink:href="#star" class="glint" style="animation-duration:${duration}s;animation-delay:${delay}s"/>
  </g>`;
});

// Each ribbon is an independent layer of stardust moving along a nebula.
// Integer arithmetic keeps the checked-in SVG byte-identical across builds.
function ribbon(path, count, duration) {
  const dots = [];
  for (let i = 0; i < count; i++) {
    const x = (i * 103 + 37) % 2172;
    const y = (i * 97 + 17) % 724;
    dots.push(`<circle cx="${x}" cy="${y}" r="${2 + i % 5}"/>`);
  }
  return `  <g transform="${path}">
    <g class="dust" style="animation-duration:${duration}s">${dots.join("")}</g>
  </g>`;
}

const svg = `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="2172" height="724" viewBox="0 0 2172 724" role="img" aria-labelledby="name">
  <title id="name">CoAI</title>
  <defs>
    <image id="logo" width="2172" height="724" xlink:href="data:image/png;base64,${original.toString("base64")}"/>
    <mask id="ink" maskUnits="userSpaceOnUse" x="0" y="0" width="2172" height="724" style="mask-type:alpha">
      <use xlink:href="#logo"/>
    </mask>
    <radialGradient id="aura">
      <stop stop-color="#fff"/>
      <stop offset=".28" stop-color="#73faff" stop-opacity=".72"/>
      <stop offset="1" stop-color="#7d9aff" stop-opacity="0"/>
    </radialGradient>
    <g id="star">
      <circle r="68" fill="url(#aura)"/>
      <path d="M0 -44 Q3 -4 35 0 Q3 4 0 44 Q-3 4 -35 0 Q-3 -4 0 -44" fill="white"/>
    </g>
    <linearGradient id="tail">
      <stop stop-color="#44dfff" stop-opacity="0"/>
      <stop offset="1" stop-color="white"/>
    </linearGradient>
  </defs>
  <style>
    .glint { animation: pulse 4s ease-in-out infinite; }
    .dust { fill: #ddfcff; animation: drift 9s ease-in-out infinite alternate; }
    .comet { opacity: 0; animation: fly 8s ease-out infinite; }
    .orbit { stroke-dasharray: 8 92; animation: orbit 5s ease-in-out infinite; }
    @keyframes pulse {
      0%, 60%, 100% { opacity: 0; transform: scale(.36); }
      78% { opacity: 1; transform: scale(1.36); }
    }
    @keyframes drift {
      from { transform: translate(-48px, 48px); opacity: .18; }
      to { transform: translate(76px, -52px); opacity: .95; }
    }
    @keyframes fly {
      0% { transform: translate(-80px, 50px); opacity: 0; }
      5%, 14% { opacity: 1; }
      23%, 100% { transform: translate(570px, -340px); opacity: 0; }
    }
    @keyframes orbit {
      0%, 18% { stroke-dashoffset: 9; opacity: 0; }
      30%, 64% { opacity: 1; }
      80%, 100% { stroke-dashoffset: -101; opacity: 0; }
    }
    @media (prefers-reduced-motion: reduce) {
      #sky { display: none; }
    }
  </style>
  <use xlink:href="#logo"/>
  <g id="sky">
    <g mask="url(#ink)">
${ribbon("translate(0 0)", 124, 6)}
${ribbon("translate(2172 724) rotate(180)", 161, 10)}
      <g transform="translate(70 540)"><g class="comet">
        <path fill="url(#tail)" d="M-190 114 L0 -6 V6Z"/><circle r="10" fill="white"/>
      </g></g>
      <g transform="translate(1400 475)"><g class="comet" style="animation-delay:-4s">
        <path fill="url(#tail)" d="M-190 114 L0 -6 V6Z"/><circle r="10" fill="white"/>
      </g></g>
    </g>
${glints.join("\n")}
    <path class="orbit" d="M594 560 C696 592 1190 290 1134 234" pathLength="100"
          fill="none" stroke="#f1ffff" stroke-width="8" stroke-linecap="round"/>
  </g>
</svg>
`;
writeFileSync(asset("coai-wordmark.svg"), svg);
