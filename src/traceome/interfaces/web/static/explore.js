(() => {
  const byId = id => document.getElementById(id)
  const { run, revision, turns, report, basis } = byId('explore').dataset
  const key = 'traceome:explore:v2:' + run + ':' + revision
  const thread = byId('thread')
  const form = byId('ask-run')
  const input = byId('question')
  const submit = form.querySelector('[type="submit"]')
  const clear = byId('clear-chat')
  const examples = byId('suggestions')
  const error = byId('chat-error')
  const status = byId('chat-status')
  const answers = []
  let busy = false

  function element(tag, text, kind) {
    const node = document.createElement(tag)
    if (text) node.textContent = text
    if (kind) node.className = kind
    return node
  }

  function sourceLink(source) {
    const link = element('a', source.label, 'source')
    const params = source.claim_id && report && basis
      ? { stage: 'reporting', anchor_id: report, basis_digest: basis, claim_id: source.claim_id }
      : { event: source.event_id }
    link.href = '/workspace/' + run + '?' + new URLSearchParams(params)
    return link
  }

  function groupList(label, members) {
    const title = label + ' · ' + members.length
    if (!members.length) return element('span', title)
    const details = element('details')
    details.append(element('summary', title))
    for (const target of members) {
      const button = element('button', target)
      button.type = 'button'
      button.title = 'Ask about ' + target
      button.addEventListener('click', () => fill('What does ' + target + ' show?'))
      details.append(button)
    }
    return details
  }

  function evidenceCard(card) {
    const section = element('section', null, 'evidence-card ' + card.kind)
    section.append(element('h3', card.title))
    for (const line of card.lines) section.append(element('p', line))
    for (const step of card.parents || []) {
      const source = element('div', null, 'members')
      const label = 'Input from read ' + step.reference + ' · ' + step.group.label
      source.append(element('p', step.selection), groupList(label, step.group.target_ids))
      section.append(source)
    }
    if (card.groups.length) {
      const groups = element('div', null, 'members')
      for (const group of card.groups) groups.append(groupList(group.label, group.target_ids))
      section.append(groups)
    }
    const sources = element('div', null, 'citations')
    sources.append(...card.sources.map(sourceLink))
    section.append(sources)
    return section
  }

  function render(answer) {
    if (answer.run_id !== run || answer.revision !== revision) throw new Error()
    const pair = element('article', null, 'exchange')
    pair.append(element('p', answer.question, 'asked'))
    pair.append(...answer.cards.map(evidenceCard))
    const trace = element('details', null, 'trace')
    const count = answer.reads.length
    trace.append(element('summary', count + (count === 1 ? ' evidence read' : ' evidence reads')))
    if (answer.steps.length) {
      const calls = element('ol')
      for (const name of answer.steps) calls.append(element('li', name))
      trace.append(calls)
    }
    const usage = [answer.requests + ' model requests']
    const missing = answer.unmeasured_requests
    if (missing !== undefined && missing < answer.requests) {
      const label = answer.scripted ? 'Scripted estimate' : 'Tokens'
      usage.push(label + (missing ? ' (lower bound)' : ''))
      usage.push(answer.input_tokens + ' input tokens', answer.output_tokens + ' output tokens')
    }
    if (missing === undefined) usage.push('Earlier usage unknown')
    else if (missing) usage.push('Usage not reported for ' + missing + ' requests')
    trace.append(element('p', usage.join(' · ')))
    pair.append(trace)
    thread.append(pair)
    answers.push(answer)
    return pair
  }

  function sync() {
    clear.hidden = !answers.length
    clear.disabled = busy
    examples.hidden = busy || answers.length > 0
    input.readOnly = busy
    submit.disabled = busy || !input.value.trim()
    form.setAttribute('aria-busy', String(busy))
    status.hidden = !busy
  }

  function fill(text) {
    if (busy) return
    input.value = text
    input.focus()
    sync()
  }

  function forget() {
    try { sessionStorage.removeItem(key) } catch {}
    answers.length = 0
    thread.replaceChildren()
    error.hidden = true
    fill('')
  }

  function history() {
    return answers.slice(-Number(turns)).map(answer => ({ revision: answer.revision, ...answer.turn }))
  }

  form.addEventListener('submit', async event => {
    event.preventDefault()
    const question = input.value.trim().replace(/[\r\n]+/g, ' ')
    if (busy || !question) return
    busy = true
    error.hidden = true
    status.textContent = 'Checking the saved run…'
    sync()
    try {
      const response = await fetch(location.pathname, {
        method: 'POST', mode: 'same-origin', cache: 'no-store',
        headers: { 'Content-Type': 'application/json', 'X-TraceOme-Explore': '1' },
        body: JSON.stringify({ revision, question, history: history() })
      })
      const answer = await response.json()
      if (!response.ok) {
        error.textContent = answer.detail || 'Could not read this run. Reopen Explore to try again.'
        error.hidden = false
        return
      }
      if (answer.question !== question) throw new Error()
      const pair = render(answer)
      input.value = ''
      try {
        sessionStorage.setItem(key, JSON.stringify(answers))
      } catch {
        byId('storage-note').textContent = 'New questions will be lost when you reload.'
      }
      pair.scrollIntoView({ block: 'start' })
    } catch {
      error.textContent = 'Could not verify the reply. Your question is still here. Try again.'
      error.hidden = false
    } finally {
      busy = false
      sync()
      input.focus({ preventScroll: true })
    }
  })

  input.addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault()
      form.requestSubmit()
    }
  })
  input.addEventListener('input', sync)
  clear.addEventListener('click', forget)
  examples.querySelectorAll('button').forEach(button =>
    button.addEventListener('click', () => fill(button.textContent)))
  try {
    const saved = JSON.parse(sessionStorage.getItem(key) || '[]')
    saved.forEach(render)
  } catch {
    forget()
    byId('storage-note').textContent = 'Chat may be lost when you reload.'
  }
  sync()
})()
