/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

let activeZoomTrigger = null;

function diagramLightbox() {
  const existing = document.querySelector(".diagram-lightbox");
  if (existing) {
    return existing;
  }

  const dialog = document.createElement("dialog");
  dialog.className = "diagram-lightbox";
  dialog.setAttribute("aria-label", "Expanded diagram");

  const image = document.createElement("img");
  image.className = "diagram-lightbox__image";
  dialog.appendChild(image);

  const close = document.createElement("button");
  close.className = "diagram-lightbox__close";
  close.type = "button";
  close.setAttribute("aria-label", "Close expanded diagram");
  close.textContent = "×";
  close.addEventListener("click", () => dialog.close());
  dialog.appendChild(close);

  dialog.addEventListener("click", (event) => {
    const bounds = dialog.getBoundingClientRect();
    const outside =
      event.clientX < bounds.left ||
      event.clientX > bounds.right ||
      event.clientY < bounds.top ||
      event.clientY > bounds.bottom;
    if (event.target === dialog && outside) {
      dialog.close();
    }
  });
  dialog.addEventListener("close", () => {
    image.removeAttribute("src");
    image.alt = "";
    if (activeZoomTrigger?.isConnected) {
      activeZoomTrigger.focus();
    }
    activeZoomTrigger = null;
  });

  document.body.appendChild(dialog);
  return dialog;
}

function openDiagram(image, trigger) {
  const dialog = diagramLightbox();
  const expanded = dialog.querySelector(".diagram-lightbox__image");
  expanded.src = image.currentSrc || image.src;
  expanded.alt = image.alt;
  activeZoomTrigger = trigger;
  dialog.showModal();
  dialog.querySelector(".diagram-lightbox__close").focus();
}

function magnifyIcon() {
  const glyph = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  glyph.setAttribute("class", "diagram-zoom__glyph");
  glyph.setAttribute("viewBox", "0 0 24 24");
  glyph.setAttribute("aria-hidden", "true");

  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute(
    "d",
    "M9.5 3A6.5 6.5 0 0 1 16 9.5c0 1.61-.59 3.09-1.56 4.23l.27.27h.79l5 5-1.5 1.5-5-5v-.79l-.27-.27A6.47 6.47 0 0 1 9.5 16 6.5 6.5 0 1 1 9.5 3M9 5v4H5v1h4v4h1v-4h4V9h-4V5H9Z",
  );
  glyph.appendChild(path);
  return glyph;
}

function discardDiagramLightbox() {
  const dialog = document.querySelector(".diagram-lightbox");
  if (!dialog) {
    return;
  }

  activeZoomTrigger = null;
  if (dialog.open) {
    dialog.close();
  }
  dialog.remove();
}

function enhanceDiagrams() {
  document.querySelectorAll('.md-typeset img[src$=".svg"]').forEach((image) => {
    if (image.closest(".diagram-zoom")) {
      return;
    }

    const button = document.createElement("button");
    button.className = "diagram-zoom";
    button.type = "button";
    button.setAttribute("aria-haspopup", "dialog");
    button.setAttribute("aria-label", `Enlarge ${image.alt || "diagram"}`);

    image.parentNode.insertBefore(button, image);
    button.appendChild(image);

    const icon = document.createElement("span");
    icon.className = "diagram-zoom__icon";
    icon.setAttribute("aria-hidden", "true");
    icon.appendChild(magnifyIcon());
    button.appendChild(icon);
    button.addEventListener("click", () => openDiagram(image, button));
  });
}

function initializeDiagrams() {
  discardDiagramLightbox();
  enhanceDiagrams();
}

if (typeof document$ !== "undefined") {
  document$.subscribe(initializeDiagrams);
} else if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initializeDiagrams);
} else {
  initializeDiagrams();
}
