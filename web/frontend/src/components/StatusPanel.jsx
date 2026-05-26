import { useEffect, useReducer, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'

// Reducer that prevents a polling update from reverting an optimistic cancel
function statusReducer(prev, action) {
  if (action === 'cancel') {
    // Spread prev when available so log_lines / steps_plan survive
    return { ...(prev ?? {}), status: 'cancelled', step_name: 'Cancelled' }
  }
  if (prev?.status === 'cancelled' &&
      (action?.status === 'running' || action?.status === 'queued')) {
    return prev
  }
  // Backend confirmed cancellation 
  if (action?.status === 'cancelled') {
    sessionStorage.removeItem('cancelledJobId')
  }
  return action
}

export default function StatusPanel({ jobId, onReset }) {
  const [status, setStatus]     = useReducer(statusReducer, null)
  const [cancelling, setCancelling] = useState(false)
  const logRef   = useRef(null)
  const navigate = useNavigate()

  // Poll for status
  useEffect(() => {
    if (!jobId) return
    let stopped = false

    const poll = async () => {
      try {
        const res  = await fetch(`/api/status/${jobId}`)
        const data = await res.json()
        if (!stopped) setStatus(data)
        if (['done', 'error', 'cancelled'].includes(data.status)) return
        if (!stopped) setTimeout(poll, 2000)
      } catch {
        if (!stopped) setTimeout(poll, 3000)
      }
    }
    poll()
    return () => { stopped = true }
  }, [jobId])

  // On mount (or jobId change): restore optimistic-cancel state from sessionStorage
  useEffect(() => {
    if (!jobId) return
    const cancelledId = sessionStorage.getItem('cancelledJobId')
    if (cancelledId === jobId) {
      setStatus('cancel')
    } else if (cancelledId) {
      sessionStorage.removeItem('cancelledJobId')
    }
  }, [jobId])

  // Auto-scroll log to bottom
  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight
    }
  }, [status?.log_lines?.length])

  const handleCancel = async () => {
    setCancelling(true)
    try {
      const res = await fetch('/api/cancel', { method: 'POST' })
      if (res.ok) {
        sessionStorage.setItem('cancelledJobId', jobId)
        setStatus('cancel')
      }
    } catch { /* ignore */ }
  }

  const handleViewResults = () => {
    const runId = status?.models_run_id
    navigate(runId ? `/dashboard/${runId}` : '/')
  }

  // Initial waiting state
  if (!status) {
    return (
      <div className="sp-card">
        <div className="status-header">
          <div className="status-dot queued" />
          <span className="status-label">Waiting for first response…</span>
        </div>
      </div>
    )
  }

  // Derived state
  const stepsPlan = status.steps_plan ?? []
  const jobDone = status.status === 'done'
  const jobError = status.status === 'error'
  const jobCancelled = status.status === 'cancelled'
  const jobRunning = status.status === 'running' || status.status === 'queued'
  const currentLabel = status.step_name
  const currentIndex = stepsPlan.indexOf(currentLabel)  // -1 when "Queued"

  const getState = i => {
    if (jobDone) return 'done'
    if (jobError && i === currentIndex) return 'error'
    if ((jobError || jobCancelled) && i < currentIndex) return 'done'
    if (currentIndex > i) return 'done'
    if (currentIndex === i) return 'current'
    return 'upcoming'
  }

  // Last non-empty line of the traceback
  const errorSummary = (() => {
    if (!status.error) return 'An unexpected error occurred.'
    const lines = status.error.split('\n').filter(l => l.trim())
    return lines[lines.length - 1] ?? 'An unexpected error occurred.'
  })()

  // Render

  return (
    <div className="status-panel">

      {/*  Stepper card */}
      <div className="sp-card" style={{ marginBottom: 12 }}>

        {/* Header row — label left, Cancel right, only while running */}
        {jobRunning && (
          <div
            className="status-header"
            style={{
              justifyContent: 'space-between',
              borderBottom: '1px solid #D2D2D7',
              paddingBottom: 12,
              marginBottom: stepsPlan.length > 0 ? 20 : 12,
            }}
          >
            <span className="status-label">{status.step_name} …</span>
            <button
              className="btn-cancel"
              onClick={handleCancel}
              disabled={cancelling}
            >
              {cancelling ? 'Cancelling…' : 'Cancel'}
            </button>
          </div>
        )}

        {/* Horizontal step indicators */}
        {stepsPlan.length > 0 && (
          <div
            className="stepper-h"
            style={{ marginBottom: (jobCancelled || jobError || jobDone) ? 20 : 0 }}
          >
            {stepsPlan.flatMap((label, i) => {
              const state    = getState(i)
              const isLast   = i === stepsPlan.length - 1
              const connDone = state === 'done'

              const step = (
                <div key={`s${i}`} className="stepper-h-step">
                  <div className={`stepper-h-circle stepper-h-circle-${state}`}>
                    {state === 'done'  && '✓'}
                    {state === 'error' && '✗'}
                  </div>
                  <span className={`stepper-h-label stepper-h-label-${state}`} style={label === 'Preprocessing' ? { whiteSpace: 'nowrap' } : undefined}>
                    {label}
                  </span>
                </div>
              )
              if (isLast) return [step]
              return [step, <div key={`c${i}`} className={`stepper-h-conn${connDone ? ' done' : ''}`} />]
            })}
          </div>
        )}

        {/* Done: view results + new run */}
        {jobDone && (
          <div style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
            <button className="btn btn-primary" onClick={handleViewResults}>
              View Results →
            </button>
            {onReset && (
              <button className="btn btn-secondary" onClick={onReset}>
                New run
              </button>
            )}
          </div>
        )}

        {/* Cancelled state card */}
        {jobCancelled && (
          <div className="sp-state-card">
            <div className="sp-state-icon sp-state-icon-cancelled" />
            <div className="sp-state-body">
              <p className="sp-state-title">Run cancelled</p>
              <p className="sp-state-desc">
                The pipeline was stopped between steps. Partial outputs may
                exist in <code>outputs/</code> for the steps that completed.
              </p>
              {onReset && (
                <button className="btn btn-primary" onClick={onReset} style={{ marginTop: 12 }}>
                  Try again
                </button>
              )}
            </div>
          </div>
        )}

        {/* Error state card */}
        {jobError && (
          <div className="sp-state-card">
            <div className="sp-state-icon sp-state-icon-error" />
            <div className="sp-state-body">
              <p className="sp-state-title">Something went wrong</p>
              <p className="sp-state-desc sp-state-desc-mono">{errorSummary}</p>
              {onReset && (
                <button className="btn btn-primary" onClick={onReset} style={{ marginTop: 12 }}>
                  Try again
                </button>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Log card */}
      <div className="sp-log-card">
        <div className="log-box" ref={logRef}>
          {status.log_lines?.length === 0 && (
            <span style={{ color: '#475569' }}>Waiting for pipeline output…</span>
          )}
          {status.log_lines?.map((line, i) => (
            <div key={i} className="log-line">{line}</div>
          ))}
        </div>
      </div>

    </div>
  )
}
