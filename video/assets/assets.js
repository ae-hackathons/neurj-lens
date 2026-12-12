/**
 * NeurJ video: shared drawings.
 *
 * Colour meanings across the whole video:
 * - `accent`: NeurJ, neurons, and anything checked against the run ("fired").
 * - `second`: J-lens and tokens.
 * Every drawing takes its colours from `KIT.colors`, so it follows the style pack.
 */
(function () {
    const { colors, fonts, mix, pill, card, text } = KIT;

    KIT.addDefs(
        `<marker id="nj-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" `
        + `orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${colors.text}"/></marker>`
        + `<marker id="nj-arrow-accent" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" `
        + `orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${colors.accent}"/></marker>`
        + `<marker id="nj-arrow-second" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" `
        + `orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${colors.second}"/></marker>`,
    );

    /** Rough width of a string in a font, for layout: CJK characters are about one em, others about 0.6 em (mono). */
    function measure(value, size, mono) {
        let w = 0;
        for (const ch of value) {
            const code = ch.codePointAt(0);
            w += code > 0x2e80 ? size * 1.0 : size * (mono ? 0.61 : 0.52);
        }
        return w;
    }

    /** Splits text into lines of at most `max` characters, at spaces. */
    function wrap(value, max) {
        const words = String(value).split(/\s+/);
        const out = [];
        let line = "";
        for (const word of words) {
            if (line && (line + " " + word).length > max) {
                out.push(line);
                line = word;
            } else {
                line = line ? line + " " + word : word;
            }
        }
        if (line) {
            out.push(line);
        }
        return out;
    }

    /**
     * Draws a checkpoint mark: a circle holding a tick (checked, fired), a cross (silent), or a question mark (cannot
     * be checked).
     *
     * @param options - `x`, `y` (centre), `kind` ("yes", "no" or "ask"), `size` (diameter, 44), `opacity` (1).
     * @returns SVG.
     */
    function checkMark(options) {
        const { x, y, kind = "yes", size = 44, opacity = 1 } = options;
        if (opacity <= 0.001) {
            return "";
        }
        const r = size / 2;
        let svg = `<g opacity="${opacity}">`;
        if (kind === "yes") {
            svg += `<circle cx="${x}" cy="${y}" r="${r}" fill="${colors.accent}"/>`;
            svg += `<path d="M${x - r * 0.45},${y + r * 0.02} L${x - r * 0.1},${y + r * 0.36} L${x + r * 0.48},${y - r * 0.34}" `
                + `fill="none" stroke="${colors.background}" stroke-width="${size * 0.11}" stroke-linecap="round" `
                + `stroke-linejoin="round"/>`;
        } else if (kind === "no") {
            svg += `<circle cx="${x}" cy="${y}" r="${r - 1.5}" fill="${colors.surface}" stroke="${colors.dim}" `
                + `stroke-width="3"/>`;
            const d = r * 0.36;
            svg += `<path d="M${x - d},${y - d} L${x + d},${y + d} M${x + d},${y - d} L${x - d},${y + d}" `
                + `stroke="${colors.dim}" stroke-width="${size * 0.09}" stroke-linecap="round"/>`;
        } else {
            svg += `<circle cx="${x}" cy="${y}" r="${r - 1.5}" fill="${colors.surface}" stroke="${colors.second}" `
                + `stroke-width="3" stroke-dasharray="6 5"/>`;
            svg += text({ x, y: y + size * 0.2, text: "?", size: size * 0.6, weight: 700, color: colors.second,
                anchor: "middle" });
        }
        return svg + "</g>";
    }

    /**
     * Draws the layer strip from the Lens anatomy artifact: 12 blocks standing for Qwen3-8B's 36 layers, the tapped
     * vector h at layer 12 (orange dot), and the lens's transport.
     *
     * mode "jlens": one arc from h to the last layer, then norm · W_U, read in tokens.
     * mode "neuj": one arc from h to each later layer, read in that layer's labelled neurons; W_U is "never used".
     *
     * @param options - `x`, `y` (top left of the first block), `mode` ("jlens" or "neuj"), `arcs` (0 to 1, how far the
     *     arcs have drawn), `checks` (0 to 1, the checkpoint marks: one at the output for "jlens", one under every
     *     later layer for "neuj"), `checkKind` ("ask", "yes" or "no", the marks' kind), `scale` (1), `opacity` (1),
     *     `caption` (true: draw the transport's caption above the arcs).
     * @returns SVG. The strip is about 1250 px wide and 300 px tall at scale 1.
     */
    function strip(options) {
        const {
            x, y, mode = "jlens", arcs = 1, checks = 0, checkKind = "ask", scale = 1, opacity = 1, caption = true,
        } = options;
        if (opacity <= 0.001) {
            return "";
        }
        const bw = 72;
        const gap = 14;
        const bh = 52;
        const tapIndex = 4;
        const cx = (i) => i * (bw + gap) + bw / 2;
        const tone = mode === "jlens" ? colors.second : colors.accent;
        const markerId = mode === "jlens" ? "nj-arrow-second" : "nj-arrow-accent";
        let svg = `<g opacity="${opacity}" transform="translate(${x},${y}) scale(${scale})">`;
        // Blocks
        for (let i = 0; i < 12; i++) {
            const later = i > tapIndex;
            svg += `<rect x="${i * (bw + gap)}" y="0" width="${bw}" height="${bh}" rx="8" fill="${colors.surface}" `
                + `stroke="${later && mode === "neuj" ? mix(colors.accent, colors.border, 0.55) : colors.text}" `
                + `stroke-width="2"/>`;
        }
        const labels = [[0, "L0"], [8, "L24"], [11, "L35"]];
        for (const [i, label] of labels) {
            svg += text({ x: cx(i), y: bh + 40, text: label, size: 26, color: colors.dim, anchor: "middle",
                font: fonts.mono });
        }
        svg += text({ x: cx(tapIndex), y: bh + 40, text: "L12", size: 26, weight: 700, anchor: "middle",
            font: fonts.mono });
        // Output: norm · W_U
        const ux = 12 * (bw + gap) + 30;
        const uw = 170;
        const ghost = mode === "neuj";
        svg += `<rect x="${ux}" y="0" width="${uw}" height="${bh}" rx="8" `
            + `fill="${ghost ? "none" : mix(colors.second, colors.surface, 0.85)}" `
            + `stroke="${ghost ? colors.border : colors.second}" stroke-width="2" `
            + `${ghost ? 'stroke-dasharray="6 6"' : ""}/>`;
        svg += text({ x: ux + uw / 2, y: bh / 2 + 10, text: "norm · W_U", size: 26, anchor: "middle",
            color: ghost ? colors.dim : colors.text, font: fonts.mono });
        if (ghost) {
            svg += text({ x: ux + uw / 2, y: bh + 40, text: "never used", size: 26, anchor: "middle",
                color: colors.dim });
        } else {
            svg += text({ x: ux + uw / 2, y: bh + 40, text: "tokens", size: 26, anchor: "middle",
                color: colors.second, weight: 600 });
            svg += `<path d="M${11 * (bw + gap) + bw},${bh / 2} L${ux - 4},${bh / 2}" stroke="${colors.text}" `
                + `stroke-width="2" marker-end="url(#nj-arrow)" opacity="${arcs >= 0.999 ? 1 : 0}"/>`;
        }
        // Arcs
        const sx = cx(tapIndex);
        const targets = mode === "jlens" ? [11] : [5, 6, 7, 8, 9, 10, 11];
        targets.forEach((t, k) => {
            const ex = cx(t);
            const height = mode === "jlens" ? 150 : 40 + k * 22;
            const d = `M${sx},${-4} Q${(sx + ex) / 2},${-height * 2} ${ex},${-6}`;
            const local = Math.max(0, Math.min(1, arcs * (mode === "jlens" ? 1 : 1.4) - k * 0.06));
            if (local > 0) {
                svg += `<path d="${d}" pathLength="1" stroke-dasharray="1 1" stroke-dashoffset="${1 - local}" `
                    + `fill="none" stroke="${tone}" stroke-width="${mode === "jlens" ? 4 : 3.2}" `
                    + `${local >= 0.999 ? `marker-end="url(#${markerId})"` : ""}/>`;
            }
        });
        if (caption && arcs > 0.6) {
            const o = Math.min(1, (arcs - 0.6) / 0.4);
            const capY = mode === "jlens" ? -170 : -205;
            const cap = mode === "jlens"
                ? "averaged Jacobian to the last layer"
                : "the same averaged Jacobian, to every later layer";
            svg += text({ x: (sx + cx(11)) / 2, y: capY, text: cap, size: 28, anchor: "middle", color: tone,
                weight: 600, opacity: o });
        }
        // Tap
        svg += `<circle cx="${sx}" cy="0" r="11" fill="${colors.accent}" stroke="${colors.background}" stroke-width="3"/>`;
        svg += text({ x: sx - 22, y: -16, text: "h", size: 34, weight: 700, anchor: "end", font: fonts.mono,
            italic: true });
        // Checkpoints
        if (checks > 0) {
            if (mode === "jlens") {
                svg += checkMark({ x: ux + uw / 2, y: bh + 96, kind: checkKind, size: 48, opacity: checks });
            } else {
                targets.forEach((t, k) => {
                    const o = Math.max(0, Math.min(1, checks * 1.6 - k * 0.09));
                    svg += checkMark({ x: cx(t), y: bh + 96, kind: checkKind, size: 44, opacity: o });
                });
            }
        }
        return svg + "</g>";
    }

    /**
     * Draws one NeurJ readout line as a card: the unit's layer, its label, and what the run says about it.
     *
     * @param options - `x`, `y` (top left), `width` (720), `layer` ("L31"), `label` (the catalog label's text),
     *     `state` ("fired", "silent" or "forecast"), `act` (for "fired": activation over the unit's top-0.1% threshold,
     *     e.g. 12.9), `strike` (0 to 1: a silent line being struck out), `highlight` (0 to 1: an accent border),
     *     `size` (label size, 28), `maxChars` (per line, from the width), `opacity` (1).
     * @returns SVG. Height is 40 + 36 per label line (about 76 or 112).
     */
    function unitCard(options) {
        const {
            x, y, width = 720, layer = "", label = "", state = "forecast", act = null, strike = 0, highlight = 0,
            size = 28, opacity = 1,
        } = options;
        if (opacity <= 0.001) {
            return "";
        }
        const badgeW = state === "fired" ? 190 : 150;
        const textX = x + 116;
        const maxChars = options.maxChars || Math.floor((width - 116 - badgeW - 30) / (size * 0.5));
        const rows = wrap(label, maxChars).slice(0, 2);
        const height = 40 + rows.length * (size + 8);
        const fade = 1 - 0.55 * strike;
        let svg = `<g opacity="${opacity * fade}">`;
        svg += card({ x, y, width, height, radius: 16,
            borderColor: highlight > 0 ? mix(colors.border, colors.accent, highlight) : colors.border,
            borderWidth: 2 + highlight * 2 });
        svg += pill({ x: x + 20, y: y + height / 2 - 22, text: layer, height: 44, size: 26,
            fill: colors.accentSoft, font: fonts.mono });
        rows.forEach((row, i) => {
            svg += text({ x: textX, y: y + 28 + size * 0.75 + i * (size + 8), text: row, size });
        });
        const bx = x + width - badgeW - 18;
        if (state === "fired") {
            svg += pill({ x: bx, y: y + height / 2 - 22, width: badgeW, height: 44, size: 26,
                text: act == null ? "fired" : `fired ${act}×`, fill: colors.accent, textColor: colors.background,
                anchor: "start" });
        } else if (state === "silent") {
            svg += pill({ x: bx, y: y + height / 2 - 22, width: badgeW, height: 44, size: 26, text: "silent",
                fill: colors.track, textColor: colors.dim });
        } else {
            svg += pill({ x: bx, y: y + height / 2 - 22, width: badgeW, height: 44, size: 26, text: "forecast",
                fill: colors.surface, borderColor: colors.border, textColor: colors.dim });
        }
        svg += "</g>";
        if (strike > 0) {
            const sx = x + 14;
            const ex = sx + (width - 28) * Math.min(1, strike);
            svg += `<line x1="${sx}" y1="${y + height / 2}" x2="${ex}" y2="${y + height / 2}" stroke="${colors.dim}" `
                + `stroke-width="3" opacity="${opacity}"/>`;
        }
        return svg;
    }

    /** Height of a unitCard with the same options, for stacking cards. */
    function unitCardHeight(options) {
        const { width = 720, label = "", state = "forecast", size = 28 } = options;
        const badgeW = state === "fired" ? 190 : 150;
        const maxChars = options.maxChars || Math.floor((width - 116 - badgeW - 30) / (size * 0.5));
        return 40 + wrap(label, maxChars).slice(0, 2).length * (size + 8);
    }

    /**
     * Draws a row of J-lens tokens as chips, left to right.
     *
     * @param options - `x`, `y` (top left), `tokens` (array of strings or `{ text, tone }`, tone "plain", "mark"
     *     (outlined in the J-lens color: the token that matters) or "faint"), `size` (30), `gap` (12), `reveal` (0 to
     *     1: how many chips have appeared, in order), `opacity` (1), `maxWidth` (wrap onto a new row past it).
     * @returns SVG.
     */
    function tokenRow(options) {
        const { x, y, tokens = [], size = 30, gap = 12, reveal = 1, opacity = 1, maxWidth = 1600 } = options;
        if (opacity <= 0.001) {
            return "";
        }
        let svg = `<g opacity="${opacity}">`;
        let cx = x;
        let cy = y;
        const h = size * 1.75;
        const shown = Math.round(reveal * tokens.length * 1000) / 1000;
        tokens.forEach((token, i) => {
            const t = typeof token === "string" ? { text: token, tone: "plain" } : token;
            const w = measure(t.text, size, true) + size * 1.1;
            if (cx + w > x + maxWidth) {
                cx = x;
                cy += h + gap;
            }
            const o = Math.max(0, Math.min(1, shown - i));
            if (o > 0) {
                const fill = t.tone === "faint" ? colors.track : colors.secondSoft;
                const border = t.tone === "mark" ? colors.second : "none";
                const tc = t.tone === "faint" ? colors.dim : colors.text;
                svg += `<g opacity="${o}">`;
                svg += `<rect x="${cx}" y="${cy}" width="${w}" height="${h}" rx="${h / 2}" fill="${fill}" `
                    + `stroke="${border}" stroke-width="${t.tone === "mark" ? 3 : 0}"/>`;
                svg += text({ x: cx + w / 2, y: cy + h / 2 + size * 0.35, text: t.text, size, anchor: "middle",
                    color: tc, font: fonts.mono, weight: t.tone === "mark" ? 700 : 500 });
                svg += "</g>";
            }
            cx += w + gap;
        });
        return svg + "</g>";
    }

    /**
     * Draws a prompt as boxed tokens, with chosen positions marked.
     *
     * @param options - `x`, `y` (top left), `tokens` (strings, shown as given; use "·" for a leading space if
     *     wanted), `marks` (object from index to "accent" or "second"), `size` (34), `gap` (8), `reveal` (0 to 1),
     *     `opacity` (1).
     * @returns SVG.
     */
    function promptRow(options) {
        const { x, y, tokens = [], marks = {}, size = 34, gap = 8, reveal = 1, opacity = 1 } = options;
        if (opacity <= 0.001) {
            return "";
        }
        let svg = `<g opacity="${opacity}">`;
        let cx = x;
        const h = size * 1.7;
        const shown = reveal * tokens.length;
        tokens.forEach((tok, i) => {
            const w = measure(tok, size, true) + size * 0.8;
            const o = Math.max(0, Math.min(1, shown - i));
            const mark = marks[i];
            if (o > 0) {
                const stroke = mark === "accent" ? colors.accent : mark === "second" ? colors.second : colors.border;
                const fill = mark === "accent" ? colors.accentSoft : mark === "second" ? colors.secondSoft : colors.surface;
                svg += `<g opacity="${o}"><rect x="${cx}" y="${y}" width="${w}" height="${h}" rx="10" fill="${fill}" `
                    + `stroke="${stroke}" stroke-width="${mark ? 3 : 2}"/>`;
                svg += text({ x: cx + w / 2, y: y + h / 2 + size * 0.35, text: tok, size, anchor: "middle",
                    font: fonts.mono, weight: mark ? 700 : 500 });
                svg += "</g>";
            }
            cx += w + gap;
        });
        return svg + "</g>";
    }

    /** Width of a promptRow with the same tokens, size and gap. */
    function promptRowWidth(options) {
        const { tokens = [], size = 34, gap = 8 } = options;
        return tokens.reduce((sum, tok) => sum + measure(tok, size, true) + size * 0.8 + gap, -gap);
    }

    KIT.addAssets({ strip, checkMark, unitCard, unitCardHeight, tokenRow, promptRow, promptRowWidth });
})();
