/**
 * Embeds a pre-rendered Plotly HTML file via <iframe>.
 * The `key` prop is set by the parent to force a reload when src changes.
 */
export default function PlotFrame({ src, height = 460 }) {
  return (
    <iframe
      src={src}
      style={{ width: '100%', height, border: 'none', display: 'block' }}
      title={src}
      loading="lazy"
    />
  )
}
