/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** 后端 API 基础地址 */
  readonly VITE_API_BASE_URL: string
  /** 与后端 AUTH_CSRF_HEADER_NAME 对齐；缺省 X-CSRF-Token */
  readonly VITE_CSRF_HEADER_NAME?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}