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

/* Fern 5.201 renders three inline actions. Preserve its native Copy,
 * Markdown and Claude controls, and expose ChatGPT as a fourth link.
 * Keep the native overflow menu as the fallback until enhancement succeeds. */
(() => {
  if (window.__gpu3gppchanPageActions) return;
  window.__gpu3gppchanPageActions = true;
  const chatGptIcon = "<svg width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\" xmlns=\"http://www.w3.org/2000/svg\"><g clip-path=\"url(#clip0_828_25337)\"><path d=\"M22.0606 9.86697C22.6034 8.23781 22.4165 6.45314 21.5485 4.97127C20.2431 2.69837 17.6188 1.52902 15.0558 2.0793C13.9156 0.794818 12.2774 0.0643507 10.5601 0.074818C7.94025 0.0688367 5.61576 1.75557 4.80978 4.24828C3.12679 4.59295 1.67408 5.64641 0.823986 7.13949C-0.491154 9.40641 -0.191341 12.264 1.56567 14.2079C1.02286 15.8371 1.20978 17.6217 2.07782 19.1036C3.38324 21.3765 6.00754 22.5458 8.57053 21.9956C9.70997 23.2801 11.3488 24.0105 13.0662 23.9993C15.6875 24.006 18.0128 22.3178 18.8188 19.8229C20.5017 19.4782 21.9545 18.4247 22.8045 16.9316C24.1182 14.6647 23.8176 11.8094 22.0614 9.86547L22.0606 9.86697ZM13.0677 22.4359C12.0188 22.4374 11.0027 22.0703 10.1974 21.3982C10.2341 21.3787 10.2976 21.3436 10.3388 21.3182L15.1029 18.5668C15.3466 18.4285 15.4961 18.169 15.4946 17.8886V11.1724L17.5081 12.335C17.5298 12.3455 17.544 12.3664 17.547 12.3903V17.9522C17.544 20.4255 15.541 22.4307 13.0677 22.4359ZM3.43483 18.3215C2.90922 17.4139 2.72006 16.35 2.90025 15.3174C2.93539 15.3384 2.99744 15.3765 3.04156 15.4019L7.80567 18.1533C8.04716 18.2946 8.34623 18.2946 8.58847 18.1533L14.4045 14.7948V17.1201C14.406 17.144 14.3948 17.1672 14.3761 17.1821L9.56044 19.9627C7.41539 21.1978 4.67595 20.4636 3.43558 18.3215H3.43483ZM2.181 7.92229C2.70436 7.01314 3.53053 6.31781 4.51445 5.95669C4.51445 5.99781 4.51221 6.07033 4.51221 6.12117V11.6247C4.51072 11.9043 4.66025 12.1638 4.90324 12.3021L10.7193 15.6599L8.70586 16.8225C8.68567 16.8359 8.66025 16.8382 8.63782 16.8285L3.82137 14.0457C1.68081 12.806 0.946603 10.0673 2.18025 7.92304L2.181 7.92229ZM18.7238 11.772L12.9077 8.41351L14.9212 7.25164C14.9414 7.23818 14.9668 7.23594 14.9892 7.24566L19.8057 10.0262C21.95 11.2651 22.6849 14.0083 21.446 16.1526C20.9219 17.0602 20.0965 17.7556 19.1133 18.1174V12.4494C19.1156 12.1698 18.9668 11.9111 18.7245 11.772H18.7238ZM20.7275 8.75594C20.6924 8.73426 20.6303 8.69687 20.5862 8.67145L15.8221 5.92005C15.5806 5.77874 15.2816 5.77874 15.0393 5.92005L9.22324 9.27856V6.95332C9.22174 6.9294 9.23296 6.90622 9.25165 6.89127L14.0674 4.11295C16.2124 2.87557 18.9548 3.61201 20.1915 5.75781C20.7141 6.66398 20.9032 7.72491 20.726 8.75594H20.7275ZM8.12866 12.9002L6.11445 11.7376C6.09277 11.7272 6.07857 11.7062 6.07558 11.6823V6.12043C6.07707 3.64416 8.08604 1.63743 10.5623 1.63893C11.6098 1.63893 12.6236 2.00678 13.4288 2.67669C13.3922 2.69613 13.3294 2.73127 13.2875 2.75669L8.52343 5.50809C8.27969 5.64641 8.13016 5.9051 8.13165 6.18547L8.12866 12.8987V12.9002ZM9.22249 10.5421L11.8131 9.04603L14.4038 10.5414V13.5328L11.8131 15.0281L9.22249 13.5328V10.5421Z\" fill=\"currentColor\"></path></g><defs><clipPath id=\"clip0_828_25337\"><rect width=\"23.6262\" height=\"24\" fill=\"currentColor\"></rect></clipPath></defs></svg>";
  let scheduled = false;

  function enhance() {
    scheduled = false;
    document.querySelectorAll('.fern-page-actions.fern-toolbar').forEach(toolbar => {
      const owned = toolbar.querySelector('[data-gpu3gppchan-page-action="chatgpt"]');
      const more = toolbar.querySelector('button[aria-label="More actions"]');
      const nativeChatGpt = toolbar.querySelector('a[href^="https://chat.openai.com/"]:not([data-gpu3gppchan-page-action])');
      const claude = toolbar.querySelector('a[href^="https://claude.ai/"]');
      const prompt = claude && new URL(claude.href).searchParams.get('q');
      if (nativeChatGpt || !more || !prompt) {
        owned?.remove();
        more?.removeAttribute('data-gpu3gppchan-overflow-replaced');
        return;
      }
      const url = new URL('https://chat.openai.com/');
      url.searchParams.set('hint', 'search');
      url.searchParams.set('q', prompt);
      let link = owned;
      if (!link) {
        link = claude.cloneNode(false);
        link.dataset.gpu3gppchanPageAction = 'chatgpt';
        link.title = 'Open in GPT';
        link.innerHTML = chatGptIcon;
        link.querySelector('svg').setAttribute('aria-hidden', 'true');
        link.querySelector('svg').setAttribute('focusable', 'false');
        link.append(document.createTextNode('Open in GPT'));
        more.after(link);
      }
      if (link.href !== url.href) link.href = url.href;
      more.setAttribute('data-gpu3gppchan-overflow-replaced', '');
    });
  }

  function schedule() {
    if (!scheduled) {
      scheduled = true;
      requestAnimationFrame(enhance);
    }
  }
  function start() {
    new MutationObserver(schedule).observe(document.body, {
      childList: true, subtree: true, attributes: true, attributeFilter: ['href']
    });
    schedule();
  }
  if (document.body) start();
  else document.addEventListener('DOMContentLoaded', start, {once: true});
})();
