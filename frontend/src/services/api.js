const DEFAULT_API_BASE_URL = 'http://127.0.0.1:8000/api'

export const API_BASE_URL = (
  import.meta.env.VITE_API_URL || DEFAULT_API_BASE_URL
).replace(/\/+$/, '')

// The health endpoint lives at the server root: /health, not /api/health.
const API_ORIGIN = API_BASE_URL.replace(/\/api$/i, '')

export class ApiError extends Error {
  constructor(message, code = 'request_failed', status = 0) {
    super(message)
    this.name = 'ApiError'
    this.code = code
    this.status = status
  }
}

async function readJson(response) {
  try {
    return await response.json()
  } catch {
    return null
  }
}

async function requestJson(url, options = {}) {
  let response

  try {
    response = await fetch(url, options)
  } catch {
    throw new ApiError(
      'Unable to reach the backend. Make sure the API server is running and try again.',
      'backend_unreachable',
      0,
    )
  }

  const payload = await readJson(response)

  if (!response.ok) {
    const contractError = payload?.error
    throw new ApiError(
      contractError?.message ||
        `Request failed with status ${response.status}.`,
      contractError?.code || 'request_failed',
      response.status,
    )
  }

  if (payload === null) {
    throw new ApiError(
      'The backend returned an unreadable response.',
      'invalid_response',
      response.status,
    )
  }

  return payload
}

export function checkHealth() {
  return requestJson(`${API_ORIGIN}/health`)
}

export function analyzeImage(file) {
  if (!file) {
    return Promise.reject(
      new ApiError('No image file was selected.', 'invalid_file', 0),
    )
  }

  const formData = new FormData()
  formData.append('file', file)

  return requestJson(`${API_BASE_URL}/analyze/image`, {
    method: 'POST',
    body: formData,
  })
}

export function getHistory(limit = 20) {
  const safeLimit = Number.isFinite(Number(limit))
    ? Math.max(1, Math.trunc(Number(limit)))
    : 20

  return requestJson(`${API_BASE_URL}/history?limit=${safeLimit}`)
}

export function reportUrl(id) {
  if (!id) {
    throw new ApiError(
      'An analysis ID is required to download a report.',
      'not_found',
      0,
    )
  }

  return `${API_BASE_URL}/report/${encodeURIComponent(id)}`
}
