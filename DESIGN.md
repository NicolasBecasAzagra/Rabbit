---
name: Rabbit
description: "Daylight: a cool blue-white page, white surfaces, navy text and slabs, one cobalt accent, carried by drawn state signs and a sleeping rabbit."
colors:
  page: "#EEF3FB"
  surface: "#FFFFFF"
  surface-raised: "#E2E9F7"
  ink: "#0C1A40"
  ink-secondary: "#4A5A82"
  cobalt: "#2B47F5"
  cobalt-hover: "#1B32C4"
  teal: "#007A6E"
  orange: "#C4400F"
  navy: "#0C1A40"
typography:
  display:
    fontFamily: "Bricolage Grotesque Variable, Inter Variable, system-ui, sans-serif"
    fontSize: "clamp(2.125rem, 1.2rem + 3.4vw, 3.75rem)"
    fontWeight: 750
    lineHeight: 1.04
    letterSpacing: "-0.028em"
  body:
    fontFamily: "Inter Variable, Inter, system-ui, sans-serif"
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.55
  data:
    fontFamily: "JetBrains Mono Variable, JetBrains Mono, SF Mono, Menlo, monospace"
    fontSize: "0.875rem"
rounded:
  sm: "6px"
  md: "10px"
  card: "14px"
  lg: "20px"
---

# Design System: Rabbit

## Overview

**Creative North Star: "Daylight"**

The page explains first and proves second. It reads in the order a new visitor asks: what it is, which models it ran, what was measured on a physical server (inside a virtual machine), then the older emulator figures, closed. Losses sit beside wins with the same weight. The mark is the word Rabbit and a sleeping rabbit.

## Colors

Values live in `website/src/styles/global.css`; `website/scripts/contrast-check.mjs` checks every text pair for WCAG AA.

- **Page** #EEF3FB, **surface** #FFFFFF, **raised** #E2E9F7.
- **Navy** #0C1A40: text, and the slabs (`.on-ink`: hero console, run section, footer).
- **Secondary text** #4A5A82.
- **Cobalt** #2B47F5: actions, links, focus, the rabbit.
- **Teal** #007A6E: ahead, works, allowed. Text only on page, surface or its soft tint.
- **Orange** #C4400F: behind, fails, blocked. Same rule.
- There is no dark mode: the owner chose the light palette, and the site shows it whatever the system theme. Code blocks and the navy slabs stay dark.

**The Not By Colour Rule.** A state always has a word and a drawn sign (triangle up or down, equals, check, cross, diamond, or one of the three squares: solid, hollow, hatched). Colour only helps to scan.

## Typography

Bricolage Grotesque (self-hosted, latin and latin-ext, optical size axis) for headings and the word mark. Inter for prose and labels. JetBrains Mono for code, logs and figures only, with tabular numerals. Labels are sentence case; no eyebrows above headings. Tracking never goes below -0.04em.

## Layout

One `.wrapper` of at most 1200px, left aligned. Sections of the home page use `.band` (56 to 112px of vertical padding), `.band-title` and `.band-lead`. Data sits on white sheets with 20px corners; rows are separated by hairlines. Tables turn into stacked rows below 640 to 760px, with labels, so nothing needs sideways scrolling on the home page.

## Depth and motion

Flat: surfaces against the page, no card shadows. One authored moment on load, the boot log arriving line by line; the verdict markers of the tool policy fill on scroll. Both resolve to their final state under reduced motion.

## Do and do not

- Do name the source file next to every table.
- Do keep "KVM virtual machine" and "physical server" together with every server figure.
- Do not write or imply that Rabbit runs directly on hardware.
- Do not lead with an emulator figure.
