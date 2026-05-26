import { BrowserRouter, Routes, Route, NavLink } from 'react-router-dom'
import Dashboard from './pages/Dashboard'
import RunPipeline from './pages/RunPipeline'
import History from './pages/History'

export default function App() {
  return (
    <BrowserRouter>
      <header className="top-nav">
        <span className="top-nav-brand">Forecasting Pipeline</span>
        <nav className="top-nav-links">
          <NavLink to="/" end>Dashboard</NavLink>
          <NavLink to="/run">Run Pipeline</NavLink>
          <NavLink to="/history">History</NavLink>
        </nav>
      </header>
      <main className="main-content">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/dashboard/:runId" element={<Dashboard />} />
          <Route path="/run" element={<RunPipeline />} />
          <Route path="/history" element={<History />} />
        </Routes>
      </main>
    </BrowserRouter>
  )
}
