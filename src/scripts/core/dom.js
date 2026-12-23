/** Small DOM helpers so feature modules stay short and consistent. */

export const select = (selector, scope = document) => scope.querySelector(selector);

export const selectAll = (selector, scope = document) => [...scope.querySelectorAll(selector)];

/**
 * Create an element with optional class, text, attributes and children.
 * Text is always set through textContent, so content can never inject HTML.
 *
 * @param {string} tagName
 * @param {{ className?: string, text?: string, attributes?: Record<string, string> }} [options]
 * @param {Array<Node | string | null | false>} [children]
 */
export function createElement(tagName, options = {}, children = []) {
  const element = document.createElement(tagName);
  const { className, text, attributes } = options;

  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  if (attributes) {
    Object.entries(attributes).forEach(([name, value]) => element.setAttribute(name, value));
  }

  children.filter(Boolean).forEach((child) => element.append(child));
  return element;
}

const SVG_NAMESPACE = "http://www.w3.org/2000/svg";

/**
 * Create an SVG element. Attribute values are converted to strings.
 *
 * @param {string} tagName
 * @param {Record<string, string | number>} [attributes]
 * @param {Array<Node>} [children]
 */
export function createSvgElement(tagName, attributes = {}, children = []) {
  const element = document.createElementNS(SVG_NAMESPACE, tagName);
  Object.entries(attributes).forEach(([name, value]) => element.setAttribute(name, String(value)));
  children.forEach((child) => element.append(child));
  return element;
}
