% SPDX-License-Identifier: GPL-3.0-or-later
% Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)
%
% Independent validation of the C++ CG / Jacobi-PCG solvers against MATLAB's
% (or GNU Octave's) built-in direct solver A\b. Works in both.
%
% Usage:
%   1. Build and run the exporter (writes solutions + summary.csv):
%        ./export_validation_cases <dir>
%   2. In MATLAB/Octave:   validate_cg('<dir>')
%
% The test matrices (dense and sparse) are rebuilt here from the same closed-form formulas
% used in tests/support/spd_generators.hpp (no random numbers involved).
function validate_cg(datadir)
  if nargin < 1, datadir = '.'; end
  cases = {'laplacian_1d_100', 100; 'diag_dominant_200', 200; ...
           'badly_scaled_100', 100; ...
           'laplacian_2d_30', 900; 'badly_scaled_2d_30', 900; ...
           'laplacian_2d_100', 10000};   % last three are solved sparse in C++
  summary = read_summary(fullfile(datadir, 'summary.csv'));
  fprintf('%-20s %-4s %6s %12s %12s %12s %12s\n', 'case', 'alg', 'iters', ...
          'relres_cpp', 'relres_ref', 'err_vs_ref', 'err_vs_true');
  ok = true;
  for c = 1:size(cases, 1)
    name = cases{c, 1}; n = cases{c, 2};
    A = build_matrix(name, n);
    xtrue = 0.5 + sin(0.1 * (1:n)');
    b = A * xtrue;
    xref = A \ b;                                % reference direct solve
    relres_ref = norm(b - A*xref) / norm(b);
    for alg = {'cg', 'pcg'}
      x = load(fullfile(datadir, [name '_' alg{1} '.csv']));
      relres = norm(b - A*x) / norm(b);
      e_ref  = norm(x - xref)  / norm(xref);
      e_true = norm(x - xtrue) / norm(xtrue);
      it = summary.(name).(alg{1});
      fprintf('%-20s %-4s %6d %12.3e %12.3e %12.3e %12.3e\n', name, alg{1}, ...
              it, relres, relres_ref, e_ref, e_true);
      % The C++ solver stopped at relres <= 1e-12; the forward error may be
      % larger by up to cond(A), so test the residual strictly and the
      % solution error against a condition-number-aware bound.
      bound = 10 * condest(sparse(A)) * 1e-12 + 1e-10;
      if relres > 2e-12 || e_ref > bound
        ok = false;
        fprintf('  ** FAIL: relres=%g (limit 2e-12), err=%g (limit %g)\n', ...
                relres, e_ref, bound);
      end
    end
  end
  if ok, disp('VALIDATION PASSED'); else, disp('VALIDATION FAILED'); end
  if ~ok, error('validate_cg:failed', 'Validation failed.'); end
end

function A = build_matrix(name, n)
  [I, J] = ndgrid(1:n, 1:n);
  switch name
    case 'laplacian_1d_100'
      A = 2*eye(n) - diag(ones(n-1,1), 1) - diag(ones(n-1,1), -1);
    case {'laplacian_2d_30', 'badly_scaled_2d_30', 'laplacian_2d_100'}
      m = round(sqrt(n));
      T = spdiags([-ones(m,1) 2*ones(m,1) -ones(m,1)], -1:1, m, m);
      A = kron(speye(m), T) + kron(T, speye(m));   % sparse 5-point Poisson
      if strcmp(name, 'badly_scaled_2d_30')
        d = 10 .^ (3 * (0:n-1)' / (n-1));
        D = spdiags(d, 0, n, n);
        A = D * A * D;
      end
    case {'diag_dominant_200', 'badly_scaled_100'}
      A = 1 ./ (1 + abs(I - J));
      A(1:n+1:end) = 0;
      A(1:n+1:end) = 1 + sum(A, 2);
      if strcmp(name, 'badly_scaled_100')
        d = 10 .^ (3 * (0:n-1)' / (n-1));
        A = diag(d) * A * diag(d);
      end
  end
end

function s = read_summary(path)
  fid = fopen(path); fgetl(fid); s = struct();
  while true
    line = fgetl(fid);
    if ~ischar(line), break; end
    f = strsplit(line, ',');
    s.(f{1}).(f{2}) = str2double(f{3});
  end
  fclose(fid);
end
