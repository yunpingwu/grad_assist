import type { GlobalThemeOverrides } from 'naive-ui'

/**
 * Naive UI 亮色主题：与 styles/main.css 的白色工作台色板同源。
 * 主色改成靛蓝，圆角放大到 8px；改主色时两处同步，组件内部不再用 :deep 覆盖。
 */
export const appTheme: GlobalThemeOverrides = {
  common: {
    fontFamily:
      "'Inter', 'Noto Sans SC', 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', 'Microsoft YaHei UI', sans-serif",

    primaryColor: '#2563eb',
    primaryColorHover: '#3b82f6',
    primaryColorPressed: '#1d4ed8',
    primaryColorSuppl: '#2563eb',
    errorColor: '#d14343',
    errorColorHover: '#df5b5b',
    errorColorPressed: '#b53636',
    errorColorSuppl: '#d14343',
    successColor: '#16865b',
    successColorHover: '#249a6d',
    successColorPressed: '#116f4a',
    successColorSuppl: '#16865b',
    warningColor: '#b7791f',
    warningColorHover: '#c98b2f',
    warningColorPressed: '#996318',
    warningColorSuppl: '#b7791f',
    infoColor: '#5f6470',
    infoColorHover: '#727886',
    infoColorPressed: '#4c505a',
    infoColorSuppl: '#5f6470',

    borderRadius: '8px',
    bodyColor: '#ffffff',
    cardColor: '#ffffff',
    modalColor: '#ffffff',
    popoverColor: '#ffffff',
    tableColor: '#ffffff',
    inputColor: '#ffffff',
    actionColor: '#f4f4f5',
    borderColor: '#e7e7eb',
    dividerColor: '#efeff2',
    textColorBase: '#18181b',
    textColor1: '#18181b',
    textColor2: '#52525b',
    textColor3: '#8e8e96',
    placeholderColor: '#a1a1aa',
    closeIconColor: '#8e8e96',
  },
  Upload: {
    draggerBorder: '1.5px dashed #d4d4d8',
    draggerBorderHover: '1.5px dashed #2563eb',
    draggerColor: 'rgba(37, 99, 235, 0.04)',
  },
  Dialog: {
    boxShadow: '0 16px 48px rgba(17, 17, 22, 0.16)',
  },
  Message: {
    boxShadow: '0 8px 24px rgba(17, 17, 22, 0.12)',
  },
}
