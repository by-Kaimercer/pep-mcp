# Contributing to pep-mcp

Thanks for your interest in contributing! This project is open to all contributors.

## Getting started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/pep-mcp.git`
3. Create a branch: `git checkout -b feature/your-feature`
4. Install dependencies: `pip install -r requirements.txt`
5. Run the end-to-end test: `python test_client.py`

## Development workflow

- The server requires PEP-RAG (https://github.com/by-Kaimercer/pep-rag) built first
- Test changes with `python test_client.py`
- Keep changes minimal and focused
- Follow the existing code style (PEP 8)

## Good first issues

Look for issues labeled `good first issue` or `help wanted`:

- Add a new tool (e.g., `list_peps_by_author`, `search_by_python_version`)
- Improve error messages for edge cases
- Add tests for BM25 fallback mode
- Documentation improvements
- Add caching for frequently accessed PEPs

## Pull request process

1. Ensure `python test_client.py` passes
2. Update README if adding new features or tools
3. Submit a PR with a clear description of changes
4. Link to any related issues

## Code of conduct

Be respectful and constructive. We welcome contributors of all experience levels.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
