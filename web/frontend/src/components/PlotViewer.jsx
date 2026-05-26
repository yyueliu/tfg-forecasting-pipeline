import Plotly from 'plotly.js-dist-min'
import createPlotlyComponent from 'react-plotly.js/factory'

const Plot = createPlotlyComponent(Plotly)

/**
 * Renders a Plotly figure received as {data, layout} JSON from the API.
 * Uses the minimal Plotly bundle to keep the initial load fast.
 */
export default function PlotViewer({ fig, height }) {
  if (!fig) return null

  const layout = {
    ...fig.layout,
    autosize: true,
    height: height ?? fig.layout?.height ?? 380,
    margin: { l: 50, r: 20, t: 50, b: 50, ...(fig.layout?.margin ?? {}) },
    paper_bgcolor: 'white',
    plot_bgcolor: 'white',
  }

  return (
    <Plot
      data={fig.data}
      layout={layout}
      style={{ width: '100%' }}
      useResizeHandler
      config={{ responsive: true, displayModeBar: true, displaylogo: false }}
    />
  )
}
