// The server owns the selection. Only keep local disclosures and unfinished inputs during refresh.
(() => {
  const byId = id => document.getElementById(id)
  const notice = byId('notice')
  let preserved
  const background = detail => ['watch', 'replay-tick'].includes(detail.requestConfig?.elt?.id)

  function warn(text, url) {
    const link = document.createElement('a')
    link.href = url
    link.textContent = 'Open run'
    notice.replaceChildren(text, link)
    notice.hidden = false
  }

  document.addEventListener('journey:changed', () => {
    const changed = byId('changed')
    if (!changed) return
    byId('watch')?.remove()
    document.querySelector('.callout.pending')?.remove()
    document.querySelector('.context .state')?.remove()
    document.querySelector('.context .follow')?.remove()
    changed.hidden = false
  })

  document.addEventListener('htmx:beforeSwap', ({detail}) => {
    if (detail.xhr.status === 204) {
      notice.hidden = true
      return
    }
    if (detail.isError) {
      const error = new DOMParser().parseFromString(detail.xhr.responseText, 'text/html')
      const message = error.getElementById('error-text')?.textContent
      warn(message || 'Could not refresh. The previous view is still shown.', location.pathname)
      return
    }
    if (!detail.shouldSwap || detail.target.id !== 'desk') return
    const refresh = background(detail)
    const values = new Map()
    const panels = new Map()
    if (refresh) {
      for (const el of document.querySelectorAll('#desk details[id]')) panels.set(el.id, el.open)
      for (const input of document.querySelectorAll('#desk input[id]')) {
        values.set(input.id, {value: input.value, checked: input.checked})
      }
    }
    preserved = {
      refresh, panels, values,
      scroll: byId('journey')?.scrollTop,
      stage: byId('desk')?.dataset.stage,
      anchor: detail.requestConfig?.path?.split('#')[1],
    }
    notice.hidden = true
  })

  document.addEventListener('htmx:afterSwap', () => {
    if (!preserved) return
    const {refresh, panels, values, scroll, stage, anchor} = preserved
    preserved = null
    const current = byId('desk')?.dataset.stage
    for (const [id, open] of panels) {
      if (stage !== current && (id === 'stage-' + current || id === 'stage-' + stage)) continue
      const panel = byId(id)
      if (panel) panel.open = open
    }
    for (const [id, state] of values) {
      const input = byId(id)
      if (input) Object.assign(input, state)
    }
    const journey = byId('journey')
    if (journey && scroll && current === stage) journey.scrollTop = scroll
    if (!refresh && !anchor) byId('stage-content')?.focus({preventScroll:true})
  })

  document.addEventListener('htmx:sendError', ({detail}) => {
    const retry = detail.requestConfig?.elt?.id === 'watch'
    warn(retry ? 'Connection interrupted. Retrying with the last recorded view visible.' :
      'Connection interrupted. The last recorded view is still visible.', location.pathname)
  })
  document.addEventListener('click', event => {
    const menu = byId('metadata')
    if (menu && !menu.contains(event.target)) menu.open = false
  })
  document.addEventListener('keydown', event => {
    if (event.key !== 'Escape') return
    const menu = byId('metadata')
    if (menu?.open) {
      menu.open = false
      menu.querySelector('summary').focus()
    }
    notice.hidden = true
  })
})()
