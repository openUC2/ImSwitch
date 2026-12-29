// jest-dom adds custom jest matchers for asserting on DOM nodes.
// allows you to do things like:
// expect(element).toHaveTextContent(/react/i)
// learn more: https://github.com/testing-library/jest-dom
import '@testing-library/jest-dom';

// A test must not reach a microscope: the web app's default address, http://localhost, is a live
// ImSwitch on a computer that runs one. A request that a test does not mock fails like a server
// that is not there.
window.XMLHttpRequest.prototype.send = function () {
  setTimeout(() => this.dispatchEvent(new Event('error')));
};
